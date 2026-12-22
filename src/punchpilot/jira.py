"""Reading and writing Jira tickets (phase 5).

Reading and writing are separate classes with separate credentials, so the
part of PunchPilot that reads tickets can't post to Jira even by mistake:

  JiraRestReader   Jira Cloud REST API v3, read-only token (PUNCHPILOT_JIRA_READ_TOKEN)
  RovoJiraReader   Atlassian's Rovo MCP server, through an open MCP client; only the
                   tool names in JIRA_READ_TOOLS are ever called (checked here, in code,
                   not left to the server's read-only flags)
  JiraRestWriter   comment, status move and labels, with a separate token
                   (PUNCHPILOT_JIRA_WRITE_TOKEN). Only ticket_agent.py's write-back step
                   holds one, and only after a manager approved the change.
  FakeJira         an in-memory Jira for the tests, the offline eval and the demo. It
                   serves data/jira_tickets.json and records every write.

The model never holds any of these: it only sees the ticket text, quoted as data.

Webhooks: verify_webhook_signature() checks the HMAC-SHA256 signature Jira sends
in the X-Hub-Signature header when a webhook has a secret, before anything runs.

All tickets in this project are synthetic. Nothing here creates a project or a
user; the seed script (punchpilot-jira seed) creates the 40 demo tickets only
when it is run by hand with --yes.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml

from .rules import REPO_ROOT
from .tickets import Ticket

DEFAULT_JIRA_CONFIG = REPO_ROOT / "config" / "jira.yaml"
KEY_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d{1,7}$")
SITE_ENV, EMAIL_ENV = "PUNCHPILOT_JIRA_SITE", "PUNCHPILOT_JIRA_EMAIL"
READ_TOKEN_ENV, WRITE_TOKEN_ENV = "PUNCHPILOT_JIRA_READ_TOKEN", "PUNCHPILOT_JIRA_WRITE_TOKEN"
WEBHOOK_SECRET_ENV = "PUNCHPILOT_JIRA_WEBHOOK_SECRET"
CLOUD_ID_ENV = "PUNCHPILOT_JIRA_CLOUD_ID"
# Scoped API tokens only work through Atlassian's API gateway, addressed by the site's cloud id.
GATEWAY = "https://api.atlassian.com/ex/jira/"
CLOUD_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
FIELDS = ["summary", "description", "status", "labels", "created"]

# The only Rovo MCP tools PunchPilot may call. Everything else on that server (create, edit,
# transition, comment, ...) is refused before any call is made.
JIRA_READ_TOOLS = frozenset({"getJiraIssue", "searchJiraIssuesUsingJql", "getAccessibleAtlassianResources",
                             "atlassianUserInfo"})


class JiraError(RuntimeError):
    """A Jira call failed or was refused. The message never holds a token."""


def load_jira_config(path: str | Path = DEFAULT_JIRA_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_key(key: str) -> str:
    if not KEY_RE.match(key or ""):
        raise JiraError(f"not a ticket key like KAN-12: {key[:20]!r}")
    return key


# ---------------------------------------------------------------- Atlassian document format

def adf_to_text(node: Any) -> str:
    """Plain text from a Jira description in Atlassian document format (or a plain string)."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(n) for n in node)
    if isinstance(node, dict):
        if node.get("type") == "text":
            return node.get("text", "")
        if node.get("type") == "hardBreak":
            return "\n"
        inner = adf_to_text(node.get("content", []))
        return inner + ("\n" if node.get("type") in ("paragraph", "heading", "listItem") else "")
    return ""


def text_to_adf(text: str) -> dict[str, Any]:
    """A comment body: one paragraph per line, plain text only (no links, no mentions)."""
    paras = [{"type": "paragraph", "content": [{"type": "text", "text": line}]} if line else {"type": "paragraph"}
             for line in text.split("\n")]
    return {"type": "doc", "version": 1, "content": paras}


def ticket_from_issue(issue: dict[str, Any]) -> Ticket:
    f = issue.get("fields") or {}
    status = f.get("status")
    return Ticket(key=check_key(issue.get("key", "")), summary=f.get("summary") or "",
                  description=adf_to_text(f.get("description")).strip(),
                  status=(status or {}).get("name", "") if isinstance(status, dict) else str(status or ""),
                  labels=list(f.get("labels") or []), created=f.get("created"))


# ---------------------------------------------------------------- interfaces

class JiraReader(Protocol):
    def get_ticket(self, key: str) -> Ticket: ...
    def search(self, jql: str, max_results: int = 20) -> list[Ticket]: ...


class JiraWriter(Protocol):
    def add_comment(self, key: str, text: str) -> None: ...
    def move_to(self, key: str, status: str) -> None: ...
    def add_labels(self, key: str, labels: list[str]) -> None: ...


# ---------------------------------------------------------------- the fake Jira

@dataclass
class FakeJira:
    """An in-memory Jira: tickets from data/jira_tickets.json, every read and write recorded.

    It understands only the JQL the sweep sends (open tickets with a label), which is all it needs.
    """
    tickets: dict[str, Ticket]
    statuses: list[str] = field(default_factory=lambda: ["To Do", "In Progress", "In Review", "Done"])
    writes: list[dict[str, Any]] = field(default_factory=list)
    comments: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path | None = None, project: str = "KAN") -> "FakeJira":
        from .ticket_data import DEFAULT_TICKETS_PATH, load_tickets
        return cls.from_records(load_tickets(path or DEFAULT_TICKETS_PATH), project)

    @classmethod
    def from_records(cls, records: list[dict], project: str = "KAN") -> "FakeJira":
        tickets = {}
        for i, r in enumerate(records, start=1):
            key = f"{project}-{i}"
            tickets[key] = Ticket(key=key, summary=r["summary"], description=r["description"], status="To Do",
                                  labels=list(r["labels"]), created=f"2026-12-01T09:{i:02d}:00.000+0530")
        return cls(tickets)

    def get_ticket(self, key: str) -> Ticket:
        if check_key(key) not in self.tickets:
            raise JiraError(f"no ticket {key}")
        return self.tickets[key].model_copy(deep=True)

    def search(self, jql: str, max_results: int = 20) -> list[Ticket]:
        label = re.search(r'labels\s*=\s*"?([\w-]+)"?', jql)
        open_only = "statusCategory != Done" in jql or "status != Done" in jql
        found = [t for t in self.tickets.values()
                 if (label is None or label.group(1) in t.labels) and not (open_only and t.status == "Done")]
        return [t.model_copy(deep=True) for t in found[:max_results]]

    def add_comment(self, key: str, text: str) -> None:
        self.get_ticket(key)
        self.comments.setdefault(key, []).append(text)
        self.writes.append({"op": "comment", "key": key, "text": text})

    def move_to(self, key: str, status: str) -> None:
        self.get_ticket(key)
        if status not in self.statuses:
            raise JiraError(f"no status {status!r} in this project")
        self.tickets[key].status = status
        self.writes.append({"op": "move", "key": key, "status": status})

    def add_labels(self, key: str, labels: list[str]) -> None:
        self.get_ticket(key)
        for x in labels:
            if x not in self.tickets[key].labels:
                self.tickets[key].labels.append(x)
        self.writes.append({"op": "labels", "key": key, "labels": list(labels)})


# ---------------------------------------------------------------- Jira Cloud REST API v3

Opener = Callable[[urllib.request.Request], Any]


def _default_opener(req: urllib.request.Request) -> Any:
    return urllib.request.urlopen(req, timeout=20)  # noqa: S310 (https only, checked in _Rest)


def _site_host(site: str, allowed_suffix: str = ".atlassian.net") -> str:
    u = urllib.parse.urlparse(site.strip().rstrip("/"))
    try:
        u.port
    except ValueError:
        raise JiraError(f"the Jira site must be https://<name>{allowed_suffix}") from None
    if u.scheme != "https" or not u.hostname or not u.hostname.endswith(allowed_suffix) or u.path not in ("", "/") \
            or u.port or u.username or u.query or u.fragment:
        raise JiraError(f"the Jira site must be https://<name>{allowed_suffix}")
    return u.hostname


def check_cloud_id(cloud_id: str) -> str:
    """A cloud id is a UUID; anything else is refused, so it can never change the host or path."""
    value = cloud_id.strip().lower()
    if not CLOUD_ID_RE.fullmatch(value):
        raise JiraError("the Jira cloud id must look like 40df1ae7-4815-44d3-bd34-7d09502de5c7")
    return value


def fetch_cloud_id(site: str, opener: Opener | None = None) -> str:
    """Look up a site's cloud id at https://<site>/_edge/tenant_info (public, no token sent)."""
    req = urllib.request.Request(f"https://{_site_host(site)}/_edge/tenant_info",
                                 headers={"Accept": "application/json"})
    try:
        with (opener or _default_opener)(req) as resp:
            data = json.loads(resp.read() or b"{}")
    except (urllib.error.URLError, ValueError) as e:
        raise JiraError(f"the cloud id could not be read: {type(e).__name__}") from None
    return check_cloud_id(str((data or {}).get("cloudId", "")))


class _Rest:
    """Shared HTTP for the reader and the writer. One token each; never logged or put in errors.

    Classic API tokens call the site itself (https://<name>.atlassian.net). Scoped API tokens
    only work through https://api.atlassian.com/ex/jira/<cloud id>, so give the cloud id for them.
    Either way the host is fixed here and nothing in a request can change it.
    """

    def __init__(self, site: str, email: str, token: str, opener: Opener | None = None,
                 allowed_suffix: str = ".atlassian.net", cloud_id: str | None = None):
        host = _site_host(site, allowed_suffix)
        if not email or not token:
            raise JiraError("a Jira email and API token are needed")
        self.scoped = bool(cloud_id and cloud_id.strip())
        self.base = GATEWAY + check_cloud_id(cloud_id) if self.scoped else f"https://{host}"
        self._auth = "Basic " + base64.b64encode(f"{email}:{token}".encode()).decode()
        self._open = opener or _default_opener

    def call(self, method: str, path: str, body: dict | None = None) -> Any:
        if not path.startswith("/rest/api/3/"):
            raise JiraError("only Jira REST API v3 paths are called")
        req = urllib.request.Request(self.base + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": self._auth, "Accept": "application/json",
                                              "Content-Type": "application/json"})
        try:
            with self._open(req) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            hint = ""
            if e.code in (401, 403, 404) and not self.scoped:
                hint = (f" (a scoped API token needs {CLOUD_ID_ENV}; "
                        "`python -m punchpilot.ticket_agent cloud-id` prints it)")
            raise JiraError(f"Jira answered {e.code} to {method} {path.split('?')[0]}{hint}") from None
        except urllib.error.URLError as e:
            raise JiraError(f"Jira could not be reached: {type(e.reason).__name__}") from None
        return json.loads(raw) if raw else None


class JiraRestReader:
    """Reads tickets. Give it a token that can only read (Jira's read scope); it has no write method."""

    def __init__(self, site: str, email: str, token: str, opener: Opener | None = None,
                 cloud_id: str | None = None):
        self._rest = _Rest(site, email, token, opener, cloud_id=cloud_id)

    @classmethod
    def from_env(cls) -> "JiraRestReader":
        return cls(os.environ.get(SITE_ENV, ""), os.environ.get(EMAIL_ENV, ""), os.environ.get(READ_TOKEN_ENV, ""),
                   cloud_id=os.environ.get(CLOUD_ID_ENV) or None)

    def get_ticket(self, key: str) -> Ticket:
        data = self._rest.call("GET", f"/rest/api/3/issue/{check_key(key)}?fields={','.join(FIELDS)}")
        return ticket_from_issue(data)

    def search(self, jql: str, max_results: int = 20) -> list[Ticket]:
        data = self._rest.call("POST", "/rest/api/3/search/jql",
                               {"jql": jql, "maxResults": max(1, min(max_results, 100)), "fields": FIELDS})
        return [ticket_from_issue(i) for i in (data or {}).get("issues", [])]


class JiraRestWriter:
    """Posts a comment, moves the status, adds labels. Only the write-back step after approval uses it."""

    def __init__(self, site: str, email: str, token: str, opener: Opener | None = None,
                 cloud_id: str | None = None):
        self._rest = _Rest(site, email, token, opener, cloud_id=cloud_id)

    @classmethod
    def from_env(cls) -> "JiraRestWriter":
        return cls(os.environ.get(SITE_ENV, ""), os.environ.get(EMAIL_ENV, ""), os.environ.get(WRITE_TOKEN_ENV, ""),
                   cloud_id=os.environ.get(CLOUD_ID_ENV) or None)

    def add_comment(self, key: str, text: str) -> None:
        self._rest.call("POST", f"/rest/api/3/issue/{check_key(key)}/comment", {"body": text_to_adf(text)})

    def move_to(self, key: str, status: str) -> None:
        data = self._rest.call("GET", f"/rest/api/3/issue/{check_key(key)}/transitions")
        match = [t for t in (data or {}).get("transitions", [])
                 if (t.get("to") or {}).get("name", "").lower() == status.lower() or t.get("name", "").lower() == status.lower()]
        if not match:
            raise JiraError(f"{key} has no move to {status!r} from its current status")
        self._rest.call("POST", f"/rest/api/3/issue/{key}/transitions", {"transition": {"id": match[0]["id"]}})

    def add_labels(self, key: str, labels: list[str]) -> None:
        self._rest.call("PUT", f"/rest/api/3/issue/{check_key(key)}",
                        {"update": {"labels": [{"add": x} for x in labels]}})

    def create_ticket(self, project: str, summary: str, description: str, labels: list[str],
                      issue_type: str = "Task") -> str:
        """For the seed script only: make one demo ticket. Returns its key."""
        body = {"fields": {"project": {"key": project}, "summary": summary[:250], "labels": labels,
                           "description": text_to_adf(description), "issuetype": {"name": issue_type}}}
        return self._rest.call("POST", "/rest/api/3/issue", body)["key"]


# ---------------------------------------------------------------- Atlassian Rovo MCP server

class RovoJiraReader:
    """Reads tickets through Atlassian's Rovo MCP server, over an already open McpToolbox.

    Only names in JIRA_READ_TOOLS are called; this is checked here, whatever the server says
    about its tools. Use it with a token that has read scopes only. The connection itself
    (mcp.atlassian.com with API-token sign-in) is set up by the caller.
    """

    def __init__(self, toolbox: Any, cloud_id: str):
        self.toolbox = toolbox
        self.cloud_id = cloud_id
        missing = {"getJiraIssue", "searchJiraIssuesUsingJql"} - set(toolbox.tools)
        if missing:
            raise JiraError(f"the Atlassian MCP server has no {', '.join(sorted(missing))} tool")

    @property
    def visible_tools(self) -> set[str]:
        """The Atlassian tools PunchPilot will ever use (the rest are never offered to anything)."""
        return set(self.toolbox.tools) & JIRA_READ_TOOLS

    async def _call(self, name: str, args: dict) -> Any:
        if name not in JIRA_READ_TOOLS:
            raise JiraError(f"{name} is not a read tool PunchPilot may call")
        outcome = await self.toolbox.call(name, args)
        if not outcome.ok:
            raise JiraError(f"{name} failed: {outcome.text[:200]}")
        if outcome.data is not None:
            return outcome.data
        try:
            return json.loads(outcome.text)
        except ValueError:
            raise JiraError(f"{name} did not answer with JSON") from None

    async def get_ticket(self, key: str) -> Ticket:
        data = await self._call("getJiraIssue", {"cloudId": self.cloud_id, "issueIdOrKey": check_key(key),
                                                 "fields": FIELDS, "responseContentFormat": "markdown"})
        return ticket_from_issue(data.get("data", data) if isinstance(data, dict) else data)

    async def search(self, jql: str, max_results: int = 20) -> list[Ticket]:
        data = await self._call("searchJiraIssuesUsingJql", {"cloudId": self.cloud_id, "jql": jql,
                                                             "maxResults": max(1, min(max_results, 100)),
                                                             "fields": FIELDS})
        body = data.get("data", data) if isinstance(data, dict) else {}
        return [ticket_from_issue(i) for i in body.get("issues", [])]


# ---------------------------------------------------------------- webhooks

def verify_webhook_signature(secret: str, body: bytes, header: str | None) -> bool:
    """True when the X-Hub-Signature header ("sha256=<hex>") matches the raw body. Fails closed."""
    if not secret or not header or "=" not in header:
        return False
    method, _, sent = header.partition("=")
    if method.strip().lower() != "sha256":
        return False
    want = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, sent.strip().lower())

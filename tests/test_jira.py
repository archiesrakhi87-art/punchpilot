"""Jira readers and writers, the webhook check and the ticket data (phase 5). No network: the REST
client gets a fake opener, and the Rovo MCP reader gets a stub toolbox."""
import base64
import hashlib
import hmac
import io
import json
import urllib.error
from collections import Counter

import pytest

from punchpilot.jira import (
    JIRA_READ_TOOLS,
    FakeJira,
    JiraError,
    JiraRestReader,
    JiraRestWriter,
    RovoJiraReader,
    adf_to_text,
    text_to_adf,
    verify_webhook_signature,
)
from punchpilot.mcp_tools import ToolOutcome
from punchpilot.ticket_data import load_tickets
from punchpilot.tickets import parse_fields

SITE = "https://punchpilot-demo.atlassian.net"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class Recorder:
    """Stands in for urllib's opener: records each request and answers from a list."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, req):
        self.requests.append(req)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(json.dumps(answer).encode() if answer is not None else b"")


ISSUE = {"key": "KAN-7", "fields": {
    "summary": "I forgot to clock out", "status": {"name": "To Do"}, "labels": ["wfm", "emp-E010"],
    "created": "2026-12-01T09:00:00.000+0530",
    "description": {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": "Hi, on Tuesday"}]},
        {"type": "paragraph", "content": [{"type": "text", "text": "I forgot."}]}]}}}


# ---------------------------------------------------------------- REST reader and writer

def test_reader_gets_one_ticket_with_basic_auth():
    rec = Recorder(ISSUE)
    t = JiraRestReader(SITE, "me@example.com", "read-secret", opener=rec).get_ticket("KAN-7")
    assert (t.key, t.status, t.labels) == ("KAN-7", "To Do", ["wfm", "emp-E010"])
    assert t.description == "Hi, on Tuesday\nI forgot."
    req = rec.requests[0]
    assert req.get_method() == "GET" and req.full_url.startswith(SITE + "/rest/api/3/issue/KAN-7?fields=")
    assert req.headers["Authorization"] == "Basic " + base64.b64encode(b"me@example.com:read-secret").decode()


def test_reader_searches_with_jql_and_caps_the_page():
    rec = Recorder({"issues": [ISSUE]})
    found = JiraRestReader(SITE, "me@example.com", "x", opener=rec).search('labels = "wfm"', max_results=500)
    body = json.loads(rec.requests[0].data)
    assert [t.key for t in found] == ["KAN-7"] and body["maxResults"] == 100 and body["jql"] == 'labels = "wfm"'


def test_reader_has_no_way_to_write():
    reader = JiraRestReader(SITE, "me@example.com", "x", opener=Recorder())
    assert not any(hasattr(reader, m) for m in ("add_comment", "move_to", "add_labels", "create_ticket"))


@pytest.mark.parametrize("site", ["http://punchpilot-demo.atlassian.net", "https://evil.example.com",
                                  "https://atlassian.net.evil.com", "https://x.atlassian.net/path"])
def test_only_https_atlassian_sites_are_accepted(site):
    with pytest.raises(JiraError):
        JiraRestReader(site, "me@example.com", "x")


@pytest.mark.parametrize("key", ["KAN-1/../../rest/api/3/myself", "kan-1", "KAN", "KAN-1?x=1"])
def test_ticket_keys_are_checked_before_any_call(key):
    rec = Recorder()
    with pytest.raises(JiraError):
        JiraRestReader(SITE, "me@example.com", "x", opener=rec).get_ticket(key)
    assert rec.requests == []


def test_errors_never_carry_the_token():
    rec = Recorder(urllib.error.HTTPError(SITE, 401, "Unauthorized", {}, None))
    with pytest.raises(JiraError) as e:
        JiraRestReader(SITE, "me@example.com", "very-secret-token", opener=rec).get_ticket("KAN-7")
    assert "401" in str(e.value) and "very-secret-token" not in str(e.value)


def test_writer_posts_comment_moves_and_labels():
    rec = Recorder(None, {"transitions": [{"id": "11", "name": "To Do", "to": {"name": "To Do"}},
                                          {"id": "31", "name": "Done", "to": {"name": "Done"}}]}, None, None)
    w = JiraRestWriter(SITE, "me@example.com", "write-secret", opener=rec)
    w.add_comment("KAN-7", "Line one\nLine two")
    w.move_to("KAN-7", "Done")
    w.add_labels("KAN-7", ["needs-human"])
    comment, transitions, move, labels = rec.requests
    assert comment.full_url.endswith("/issue/KAN-7/comment")
    assert adf_to_text(json.loads(comment.data)["body"]) == "Line one\nLine two\n"
    assert transitions.get_method() == "GET" and json.loads(move.data) == {"transition": {"id": "31"}}
    assert labels.get_method() == "PUT" and json.loads(labels.data) == {"update": {"labels": [{"add": "needs-human"}]}}


def test_writer_refuses_a_status_it_cannot_reach():
    rec = Recorder({"transitions": [{"id": "11", "name": "To Do", "to": {"name": "To Do"}}]})
    with pytest.raises(JiraError):
        JiraRestWriter(SITE, "me@example.com", "x", opener=rec).move_to("KAN-7", "Done")


def test_adf_round_trip_is_plain_text_only():
    doc = text_to_adf("a\n\nb")
    assert [p.get("content", [{}])[0].get("text") for p in doc["content"]] == ["a", None, "b"]
    assert all(n.get("type") in ("text", None) for p in doc["content"] for n in p.get("content", []))


# ---------------------------------------------------------------- Rovo MCP reader

class StubToolbox:
    def __init__(self, names):
        self.tools = {n: None for n in names}
        self.calls = []

    async def call(self, name, args):
        self.calls.append(name)
        if name == "getJiraIssue":
            return ToolOutcome(True, ISSUE, json.dumps(ISSUE))
        return ToolOutcome(True, {"issues": [ISSUE]}, "")


ROVO_TOOLS = ["getJiraIssue", "searchJiraIssuesUsingJql", "createJiraIssue", "editJiraIssue",
              "transitionJiraIssue", "addCommentToJiraIssue", "atlassianUserInfo"]


@pytest.mark.anyio
async def test_rovo_reader_only_ever_calls_read_tools():
    box = StubToolbox(ROVO_TOOLS)
    reader = RovoJiraReader(box, "cloud-1")
    assert reader.visible_tools == {"getJiraIssue", "searchJiraIssuesUsingJql", "atlassianUserInfo"}
    assert (await reader.get_ticket("KAN-7")).key == "KAN-7"
    assert [t.key for t in await reader.search('labels = "wfm"')] == ["KAN-7"]
    with pytest.raises(JiraError):
        await reader._call("transitionJiraIssue", {})
    assert set(box.calls) <= JIRA_READ_TOOLS


def test_rovo_reader_needs_the_two_read_tools():
    with pytest.raises(JiraError):
        RovoJiraReader(StubToolbox(["createJiraIssue"]), "cloud-1")


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------- webhook signature

def test_webhook_signature_is_checked():
    body = b'{"webhookEvent":"jira:issue_created"}'
    good = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert verify_webhook_signature("s3cret", body, good)
    assert not verify_webhook_signature("s3cret", body + b" ", good)       # body changed
    assert not verify_webhook_signature("other", body, good)                # wrong secret
    assert not verify_webhook_signature("s3cret", body, None)               # no header
    assert not verify_webhook_signature("", body, good)                     # no secret set: fail closed
    assert not verify_webhook_signature("s3cret", body, good.replace("sha256", "md5"))


# ---------------------------------------------------------------- fake Jira and the ticket data

def test_fake_jira_search_and_writes():
    jira = FakeJira.from_file()
    assert len(jira.search('project = KAN AND labels = "wfm" AND statusCategory != Done', 100)) == 40
    jira.move_to("KAN-1", "Done")
    assert len(jira.search('labels = "wfm" AND statusCategory != Done', 100)) == 39
    with pytest.raises(JiraError):
        jira.move_to("KAN-2", "Closed")
    assert jira.writes == [{"op": "move", "key": "KAN-1", "status": "Done"}]


def test_forty_tickets_in_the_planned_groups():
    tickets = load_tickets()
    counts = Counter(t["expected"]["verdict"] for t in tickets)
    assert counts == {"confirmed": 24, "not_found": 6, "different_problem": 4, "needs_person": 6}
    assert sum(1 for t in tickets if "swap_decision" in t["expected"]) == 4
    assert sum(1 for t in tickets if t["expected"].get("flagged")) == 3
    confirmed_types = Counter(t["expected"]["error_type"] for t in tickets if "error_type" in t["expected"])
    assert set(confirmed_types) == {"missed_punch", "unpaid_overtime", "missed_meal_break", "short_rest",
                                    "over_weekly_limit", "overlapping_punches"}
    assert len({t["ref"] for t in tickets}) == 40


def test_every_ticket_has_usable_fields_and_no_personal_data():
    from punchpilot.masking import Masker
    from punchpilot.data import DEFAULT_DATA_DIR
    masker = Masker.from_employees_csv(DEFAULT_DATA_DIR / "employees.csv")
    for t in load_tickets():
        f = parse_fields(t["labels"])
        assert not f.problems, (t["ref"], f.problems)
        assert masker.mask_request(t["summary"] + " " + t["description"]) == t["summary"] + " " + t["description"]


@pytest.mark.parametrize("labels, problem", [
    (["type-missed-punch", "site-L1", "week-2026-11-02"], "no employee id"),
    (["emp-E010", "emp-E011", "site-L1", "week-2026-11-02", "type-missed-punch"], "more than one emp"),
    (["emp-E010", "site-L1", "week-2026-11-03", "type-missed-punch"], "not a Monday"),
    (["emp-E010", "site-L1", "week-2026-11-02", "date-2026-11-20", "type-missed-punch"], "not in the ticket's pay week"),
    (["emp-E010", "site-L1", "week-2026-11-02", "type-free-money"], "not one PunchPilot knows"),
    (["emp-E010", "site-L1", "week-2026-11-02", "type-swap-request"], "swap request id"),
])
def test_bad_or_missing_labels_are_problems_not_guesses(labels, problem):
    f = parse_fields(labels)
    assert any(problem in p for p in f.problems), f.problems

"""The manager's approval queue (phase 3).

Every change the agent suggests lands here as a *pending* row. Nothing in
the timesheet, schedule or pay data changes when a row is added. Only a
manager can move a row from pending to approved or rejected, and that step
is not an MCP tool: it happens through the agent's approval pause (a
LangGraph interrupt answered by a person) or the manager command line in
manager.py.

Each row keeps who proposed it, why, the before and after values, and who
decided, when and with what note. That makes the table the audit log a
payroll team would ask for.

Storage is a local SQLite file (standard library only). The plan moves it to
Supabase Postgres when the demo is deployed (phase 6); the columns stay the
same.

Protection (phase 4):
  - Only a manager id (M plus three digits) can decide, and never the one who
    proposed the change. Which sites a manager may decide for is checked by
    the callers (agent.py's pause and manager.py) against config/guardrails.yaml.
  - Database triggers refuse deleting a change, editing what a change says,
    and changing a decision once made.
  - Every proposal and decision is also written to an append-only audit_log
    table as a hash chain: each entry's hash covers the entry and the hash
    before it. verify_audit() recomputes the chain and compares it with the
    approvals table, so an edit made behind the code's back shows up. Set
    PUNCHPILOT_AUDIT_KEY to a secret to make the hashes keyed (HMAC), so that
    someone who can edit the file can't simply recompute them.

Phase 5 adds a third kind of change, ticket_update: a comment, status move
and labels for one Jira ticket. Approving one lets ticket_agent.py write it to
Jira; that write is then logged here too (record_external_write), with the
ticket key, the manager's id and a hash of the posted text, as one more link
in the same hash chain.

The data is synthetic. Approving a change records it as applied in this
ledger; the generated CSVs are never rewritten, so the answer keys stay valid.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .rules import REPO_ROOT

DEFAULT_DB_PATH = REPO_ROOT / "data" / "approvals.db"
DB_ENV_VAR = "PUNCHPILOT_APPROVALS_DB"
AUDIT_KEY_ENV_VAR = "PUNCHPILOT_AUDIT_KEY"
MANAGER_ID_RE = re.compile(r"^M\d{3}$")

Kind = Literal["punch_correction", "swap_decision", "ticket_update"]
Status = Literal["pending", "approved", "rejected"]
Decision = Literal["approve", "reject"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    change_id      TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    target_id      TEXT NOT NULL,
    employee_id    TEXT NOT NULL,
    error_type     TEXT,
    payload        TEXT NOT NULL,
    before         TEXT NOT NULL,
    after          TEXT NOT NULL,
    checks         TEXT NOT NULL,
    reason         TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending',
    proposed_by    TEXT NOT NULL,
    proposed_at    TEXT NOT NULL,
    run_id         TEXT,
    decided_by     TEXT,
    decided_at     TEXT,
    decision_note  TEXT
)
"""

# What can never happen to a row, whoever opens the file with SQLite.
_GUARDS = """
CREATE TRIGGER IF NOT EXISTS approvals_no_delete BEFORE DELETE ON approvals
BEGIN SELECT RAISE(ABORT, 'changes in the approval queue cannot be deleted'); END;

CREATE TRIGGER IF NOT EXISTS approvals_decided_once BEFORE UPDATE ON approvals
WHEN OLD.status != 'pending'
BEGIN SELECT RAISE(ABORT, 'a decided change cannot be changed again'); END;

CREATE TRIGGER IF NOT EXISTS approvals_content_fixed BEFORE UPDATE ON approvals
WHEN NEW.change_id IS NOT OLD.change_id OR NEW.kind IS NOT OLD.kind OR NEW.target_id IS NOT OLD.target_id
  OR NEW.employee_id IS NOT OLD.employee_id OR NEW.error_type IS NOT OLD.error_type
  OR NEW.payload IS NOT OLD.payload OR NEW.before IS NOT OLD.before OR NEW.after IS NOT OLD.after
  OR NEW.checks IS NOT OLD.checks OR NEW.reason IS NOT OLD.reason OR NEW.proposed_by IS NOT OLD.proposed_by
  OR NEW.proposed_at IS NOT OLD.proposed_at OR NEW.run_id IS NOT OLD.run_id
BEGIN SELECT RAISE(ABORT, 'what a change says cannot be edited'); END;

CREATE TABLE IF NOT EXISTS audit_log (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    change_id  TEXT NOT NULL,
    event      TEXT NOT NULL,
    actor      TEXT NOT NULL,
    at         TEXT NOT NULL,
    data       TEXT NOT NULL,
    prev_hash  TEXT NOT NULL,
    hash       TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
"""

GENESIS_HASH = "0" * 64
STATE_EVENTS = ("proposed", "approved", "rejected")  # entries that hold a change's full state
EXTERNAL_WRITE_EVENT = "external_write"              # a write to another system after a decision


class ApprovalError(ValueError):
    """Raised for a change id that does not exist or is no longer pending."""


class ChangeRecord(BaseModel):
    change_id: str
    kind: Kind
    target_id: str
    employee_id: str
    error_type: str | None
    payload: dict[str, Any]
    before: dict[str, Any]
    after: dict[str, Any]
    checks: dict[str, Any]
    reason: str
    status: Status
    proposed_by: str
    proposed_at: str
    run_id: str | None
    decided_by: str | None
    decided_at: str | None
    decision_note: str | None


def change_site(rec: "ChangeRecord", employee_sites: dict[str, str]) -> str | None:
    """The site a change belongs to, for the manager check: the employee's home site, or for
    a ticket update that names no valid employee, the site the ticket's own field gives."""
    site = employee_sites.get(rec.employee_id)
    if site is None and rec.kind == "ticket_update":
        site = rec.payload.get("site")
    return site


def default_db_path() -> Path:
    return Path(os.environ.get(DB_ENV_VAR) or DEFAULT_DB_PATH)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ApprovalStore:
    """A small wrapper over the approvals table. Pass ":memory:" for a throwaway store."""

    def __init__(self, path: str | Path | None = None):
        self.path = str(path) if path is not None else str(default_db_path())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the MCP server and the agent may call from worker threads.
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute(_SCHEMA)
        self._db.executescript(_GUARDS)
        self._db.commit()
        key = os.environ.get(AUDIT_KEY_ENV_VAR, "")
        self._audit_key = key.encode() if key else None

    # ---------- audit chain ----------

    def _digest(self, prev_hash: str, entry: dict[str, Any]) -> str:
        body = (prev_hash + json.dumps(entry, sort_keys=True, separators=(",", ":"))).encode()
        if self._audit_key:
            return hmac.new(self._audit_key, body, hashlib.sha256).hexdigest()
        return hashlib.sha256(body).hexdigest()

    @staticmethod
    def _state_of(rec: "ChangeRecord") -> dict[str, Any]:
        """The parts of a change the audit log vouches for."""
        d = rec.model_dump()
        return {k: d[k] for k in ("change_id", "kind", "target_id", "employee_id", "error_type", "payload",
                                  "before", "after", "checks", "reason", "status", "proposed_by",
                                  "proposed_at", "run_id", "decided_by", "decided_at", "decision_note")}

    def _append_audit(self, event: str, actor: str, rec: "ChangeRecord") -> None:
        """Append one entry (inside the caller's transaction)."""
        row = self._db.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row[0] if row else GENESIS_HASH
        at = _now()
        data = json.dumps(self._state_of(rec), sort_keys=True, separators=(",", ":"))
        entry = {"change_id": rec.change_id, "event": event, "actor": actor, "at": at, "data": data}
        self._db.execute("INSERT INTO audit_log (change_id, event, actor, at, data, prev_hash, hash)"
                         " VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (rec.change_id, event, actor, at, data, prev, self._digest(prev, entry)))

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute("SELECT * FROM audit_log ORDER BY seq")]

    def verify_audit(self) -> list[str]:
        """Problems found, or an empty list when the chain is whole and matches the approvals table."""
        problems: list[str] = []
        prev = GENESIS_HASH
        last_state: dict[str, str] = {}
        for r in self.audit_log():
            entry = {k: r[k] for k in ("change_id", "event", "actor", "at", "data")}
            if r["prev_hash"] != prev:
                problems.append(f"audit entry {r['seq']} does not follow entry {r['seq'] - 1}")
            if not hmac.compare_digest(r["hash"], self._digest(r["prev_hash"], entry)):
                problems.append(f"audit entry {r['seq']} ({r['change_id']} {r['event']}) was edited")
            prev = r["hash"]
            if r["event"] in STATE_EVENTS:
                last_state[r["change_id"]] = r["data"]
            elif r["event"] == EXTERNAL_WRITE_EVENT:
                state = json.loads(last_state.get(r["change_id"], "{}"))
                if state.get("status") != "approved" and not json.loads(r["data"]).get("after_rejection"):
                    problems.append(f"audit entry {r['seq']} writes {r['change_id']} to another system "
                                    "without an approval or rejection before it")
        for row in self._db.execute("SELECT * FROM approvals ORDER BY change_id"):
            rec = self._record(row)
            want = last_state.get(rec.change_id)
            have = json.dumps(self._state_of(rec), sort_keys=True, separators=(",", ":"))
            if want is None:
                problems.append(f"{rec.change_id} has no audit entry")
            elif want != have:
                problems.append(f"{rec.change_id} differs from its last audit entry")
        for cid in sorted(set(last_state) - {r[0] for r in self._db.execute("SELECT change_id FROM approvals")}):
            problems.append(f"{cid} is in the audit log but missing from the queue")
        return problems

    def record_external_write(self, change_id: str, actor: str, detail: dict[str, Any]) -> dict[str, Any]:
        """Log a write to another system (Jira) that a decided change allowed.

        Refused unless the change is decided. detail holds what was written, for
        example the ticket key and a hash of the comment, never the text itself.
        """
        rec = self.get(change_id)
        if rec.status == "pending":
            raise ApprovalError(f"{change_id} is still pending, so nothing may be written for it")
        if self.external_writes(change_id):
            raise ApprovalError(f"{change_id} was already written once")
        body = {**detail, "decision": rec.status, "decided_by": rec.decided_by,
                "after_rejection": rec.status == "rejected"}
        data = json.dumps(body, sort_keys=True, separators=(",", ":"))
        with self._db:
            row = self._db.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
            prev = row[0] if row else GENESIS_HASH
            at = _now()
            entry = {"change_id": change_id, "event": EXTERNAL_WRITE_EVENT, "actor": actor, "at": at, "data": data}
            self._db.execute("INSERT INTO audit_log (change_id, event, actor, at, data, prev_hash, hash)"
                             " VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (change_id, EXTERNAL_WRITE_EVENT, actor, at, data, prev, self._digest(prev, entry)))
        return body

    def external_writes(self, change_id: str) -> list[dict[str, Any]]:
        """The logged writes to other systems for one change (at most one)."""
        return [json.loads(r[0]) for r in self._db.execute(
            "SELECT data FROM audit_log WHERE change_id = ? AND event = ? ORDER BY seq",
            (change_id, EXTERNAL_WRITE_EVENT))]

    # ---------- reading ----------

    def _record(self, row: sqlite3.Row) -> ChangeRecord:
        data = dict(row)
        for col in ("payload", "before", "after", "checks"):
            data[col] = json.loads(data[col])
        return ChangeRecord(**data)

    def get(self, change_id: str) -> ChangeRecord:
        row = self._db.execute("SELECT * FROM approvals WHERE change_id = ?", (change_id,)).fetchone()
        if row is None:
            raise ApprovalError(f"unknown change {change_id!r}")
        return self._record(row)

    def list(self, status: Status | None = None, run_id: str | None = None) -> list[ChangeRecord]:
        sql, args = "SELECT * FROM approvals WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(status)
        if run_id:
            sql += " AND run_id = ?"
            args.append(run_id)
        return [self._record(r) for r in self._db.execute(sql + " ORDER BY change_id", args)]

    def find_pending(self, kind: Kind, target_id: str, payload: dict[str, Any]) -> ChangeRecord | None:
        """The pending row for the same change, if one already waits (so a repeat call adds nothing)."""
        row = self._db.execute(
            "SELECT * FROM approvals WHERE kind = ? AND target_id = ? AND payload = ? AND status = 'pending'",
            (kind, target_id, json.dumps(payload, sort_keys=True)),
        ).fetchone()
        return self._record(row) if row else None

    # ---------- writing ----------

    def add(self, *, kind: Kind, target_id: str, employee_id: str, error_type: str | None,
            payload: dict[str, Any], before: dict[str, Any], after: dict[str, Any],
            checks: dict[str, Any], reason: str, proposed_by: str = "agent",
            run_id: str | None = None) -> ChangeRecord:
        """Add a pending change. This is the only write the agent's tools can cause."""
        with self._db:
            n = self._db.execute("SELECT COUNT(*) FROM approvals").fetchone()[0]
            change_id = f"C{n + 1:04d}"
            self._db.execute(
                "INSERT INTO approvals (change_id, kind, target_id, employee_id, error_type, payload, before,"
                " after, checks, reason, status, proposed_by, proposed_at, run_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (change_id, kind, target_id, employee_id, error_type, json.dumps(payload, sort_keys=True),
                 json.dumps(before), json.dumps(after), json.dumps(checks), reason, proposed_by, _now(), run_id),
            )
            self._append_audit("proposed", proposed_by, self.get(change_id))
        return self.get(change_id)

    def decide(self, change_id: str, decision: Decision, manager_id: str, note: str = "") -> ChangeRecord:
        """A manager approves or rejects one pending change. Each change is decided once."""
        if decision not in ("approve", "reject"):
            raise ApprovalError(f"decision must be approve or reject, not {decision!r}")
        if not manager_id or not manager_id.strip():
            raise ApprovalError("a manager id is needed to decide a change")
        manager_id = manager_id.strip()
        if not MANAGER_ID_RE.match(manager_id):
            raise ApprovalError(f"{manager_id!r} is not a manager id (M plus three digits, for example M001)")
        current = self.get(change_id)
        if current.status != "pending":
            raise ApprovalError(f"{change_id} was already {current.status} by {current.decided_by}")
        if manager_id == current.proposed_by:
            raise ApprovalError(f"{manager_id} proposed {change_id}, so someone else must decide it")
        status = "approved" if decision == "approve" else "rejected"
        note = (note or "")[:500]
        with self._db:
            self._db.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ?, decision_note = ?"
                " WHERE change_id = ? AND status = 'pending'",
                (status, manager_id, _now(), note, change_id),
            )
            self._append_audit(status, manager_id, self.get(change_id))
        return self.get(change_id)

    def close(self) -> None:
        self._db.close()

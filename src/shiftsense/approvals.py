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

The data is synthetic. Approving a change records it as applied in this
ledger; the generated CSVs are never rewritten, so the answer keys stay valid.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .rules import REPO_ROOT

DEFAULT_DB_PATH = REPO_ROOT / "data" / "approvals.db"
DB_ENV_VAR = "SHIFTSENSE_APPROVALS_DB"

Kind = Literal["punch_correction", "swap_decision"]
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
        self._db.commit()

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
        return self.get(change_id)

    def decide(self, change_id: str, decision: Decision, manager_id: str, note: str = "") -> ChangeRecord:
        """A manager approves or rejects one pending change. Each change is decided once."""
        if decision not in ("approve", "reject"):
            raise ApprovalError(f"decision must be approve or reject, not {decision!r}")
        if not manager_id or not manager_id.strip():
            raise ApprovalError("a manager id is needed to decide a change")
        current = self.get(change_id)
        if current.status != "pending":
            raise ApprovalError(f"{change_id} was already {current.status} by {current.decided_by}")
        status = "approved" if decision == "approve" else "rejected"
        with self._db:
            self._db.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ?, decision_note = ?"
                " WHERE change_id = ? AND status = 'pending'",
                (status, manager_id.strip(), _now(), note, change_id),
            )
        return self.get(change_id)

    def close(self) -> None:
        self._db.close()

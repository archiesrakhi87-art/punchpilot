"""Rate and cost limits for the ShiftSense agent (phase 4).

Two limits are checked before a request starts:

  - requests per minute, per user: past it the request is refused,
  - a daily cap on requests, for everyone together: past it the run is
    read-only (the agent reports what it finds but queues no changes).

The other two cost limits live in the agent graph: at most `max_tool_calls`
tool calls per request (phase 3) and a token budget per request (phase 4).

Counts are kept in a small SQLite file so they hold across terminal runs,
next to the approval queue by default. Times are UTC. All data is synthetic.
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

USAGE_ENV_VAR = "SHIFTSENSE_USAGE_DB"


@dataclass(frozen=True)
class Admission:
    allowed: bool
    read_only: bool
    reason: str  # empty when allowed with nothing to say


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UsageLimits:
    def __init__(self, path: str | Path, *, per_minute: int, daily_cap: int,
                 clock: Callable[[], datetime] = _utc_now):
        self.path = str(path)
        self.per_minute = per_minute
        self.daily_cap = daily_cap
        self._clock = clock
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute("CREATE TABLE IF NOT EXISTS requests (user_id TEXT NOT NULL, at TEXT NOT NULL)")
        self._db.commit()

    @classmethod
    def from_config(cls, config: dict, path: str | Path, **kw) -> "UsageLimits":
        limits = config.get("limits", {})
        return cls(os.environ.get(USAGE_ENV_VAR) or path, per_minute=limits.get("requests_per_minute_per_user", 5),
                   daily_cap=limits.get("daily_request_cap", 200), **kw)

    def _count(self, sql: str, args: tuple) -> int:
        return self._db.execute(sql, args).fetchone()[0]

    def admit(self, user_id: str) -> Admission:
        """Check both limits and, if the request may run, count it."""
        now = self._clock()
        user_id = (user_id or "anonymous").strip() or "anonymous"
        last_minute = self._count("SELECT COUNT(*) FROM requests WHERE user_id = ? AND at > ?",
                                  (user_id, (now - timedelta(minutes=1)).isoformat()))
        if last_minute >= self.per_minute:
            return Admission(False, False, f"{user_id} sent {last_minute} requests in the last minute "
                                           f"(limit {self.per_minute})")
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        today = self._count("SELECT COUNT(*) FROM requests WHERE at >= ?", (day_start.isoformat(),))
        with self._db:
            self._db.execute("INSERT INTO requests (user_id, at) VALUES (?, ?)", (user_id, now.isoformat()))
        if today >= self.daily_cap:
            return Admission(True, True, f"daily cap of {self.daily_cap} requests reached; read-only until "
                                         "midnight UTC")
        return Admission(True, False, "")

    def close(self) -> None:
        self._db.close()

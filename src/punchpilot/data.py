"""Read the CSV files written by punchpilot.generate into small dataclasses.

Only the standard library is used here (csv and datetime), so the rule
engine has no heavy dependencies.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from .rules import REPO_ROOT

DEFAULT_DATA_DIR = REPO_ROOT / "data"


@dataclass(frozen=True)
class Employee:
    employee_id: str
    name: str
    home_location_id: str
    role: str
    skills: tuple[str, ...]
    employment_type: str  # "full_time" or "part_time"
    weekly_hour_limit: int


@dataclass(frozen=True)
class Punch:
    punch_id: str
    employee_id: str
    location_id: str
    shift_date: date
    punch_type: str  # IN, MEAL_START, MEAL_END or OUT
    timestamp: datetime


@dataclass(frozen=True)
class ScheduledShift:
    shift_id: str
    employee_id: str
    location_id: str
    date: date
    start: datetime
    end: datetime
    meal_minutes: int
    required_skill: str

    @property
    def worked_minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60) - self.meal_minutes


@dataclass(frozen=True)
class PayRecord:
    """What payroll actually paid one person for one week."""

    employee_id: str
    week_start: date
    regular_hours: float
    overtime_hours: float


@dataclass(frozen=True)
class SwapRequest:
    request_id: str
    shift_id: str
    requester_id: str
    taker_id: str
    note: str = ""  # free text the requester typed; untrusted, the guardrails check it (phase 4)


def _rows(data_dir: Path, name: str) -> list[dict]:
    with open(data_dir / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_employees(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Employee]:
    out = {}
    for r in _rows(Path(data_dir), "employees.csv"):
        out[r["employee_id"]] = Employee(
            employee_id=r["employee_id"],
            name=r["name"],
            home_location_id=r["home_location_id"],
            role=r["role"],
            skills=tuple(s for s in r["skills"].split("|") if s),
            employment_type=r["employment_type"],
            weekly_hour_limit=int(r["weekly_hour_limit"]),
        )
    return out


def load_punches(data_dir: Path = DEFAULT_DATA_DIR) -> list[Punch]:
    return [
        Punch(
            punch_id=r["punch_id"],
            employee_id=r["employee_id"],
            location_id=r["location_id"],
            shift_date=date.fromisoformat(r["shift_date"]),
            punch_type=r["punch_type"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
        )
        for r in _rows(Path(data_dir), "punches.csv")
    ]


def load_schedules(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, ScheduledShift]:
    out = {}
    for r in _rows(Path(data_dir), "schedules.csv"):
        d = date.fromisoformat(r["date"])
        out[r["shift_id"]] = ScheduledShift(
            shift_id=r["shift_id"],
            employee_id=r["employee_id"],
            location_id=r["location_id"],
            date=d,
            start=datetime.fromisoformat(r["start"]),
            end=datetime.fromisoformat(r["end"]),
            meal_minutes=int(r["meal_minutes"]),
            required_skill=r["required_skill"],
        )
    return out


def load_pay_summary(data_dir: Path = DEFAULT_DATA_DIR) -> dict[tuple[str, date], PayRecord]:
    out = {}
    for r in _rows(Path(data_dir), "pay_summary.csv"):
        rec = PayRecord(
            employee_id=r["employee_id"],
            week_start=date.fromisoformat(r["week_start"]),
            regular_hours=float(r["regular_hours"]),
            overtime_hours=float(r["overtime_hours"]),
        )
        out[(rec.employee_id, rec.week_start)] = rec
    return out


def load_swap_requests(data_dir: Path = DEFAULT_DATA_DIR) -> list[SwapRequest]:
    return [
        SwapRequest(r["request_id"], r["shift_id"], r["requester_id"], r["taker_id"], r.get("note", ""))
        for r in _rows(Path(data_dir), "swap_requests.csv")
    ]


def load_answer_key(data_dir: Path = DEFAULT_DATA_DIR, name: str = "answer_key_timesheet.csv") -> list[dict]:
    return _rows(Path(data_dir), name)

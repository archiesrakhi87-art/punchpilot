"""The logic behind the wfm-mcp tools, as plain Python.

server.py wraps these functions as MCP tools. Keeping the logic here means
each tool can be tested without starting a server, and the MCP layer stays
thin.

Every function:
  - checks its inputs and raises ToolInputError with a plain-words message
    (listing the valid values) when something is wrong,
  - reads only the phase 1 data and rule engine (no AI, nothing is changed),
  - returns a Pydantic model that names people only by employee id,
  - is passed through the Masker before it is returned, as a safety net.

All data is synthetic. In this phase every tool is read-only.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from . import data as d
from .checks import ERROR_TYPES, Finding, overtime_minutes, run_all_checks
from .masking import Masker
from .rules import DEFAULT_RULES_PATH, load_rules
from .swaps import SWAP_CHECKS, check_swap as run_swap_check
from .timesheet import build_workdays, week_start

MAX_EXCEPTION_ROWS = 200
MAX_COVER_NAMES = 5
WEEKLY_ERROR_TYPES = ("unpaid_overtime", "over_weekly_limit")


class ToolInputError(ValueError):
    """Raised when a tool gets an id or period it cannot use."""


# ---------------------------------------------------------------- output models

class EmployeeInfo(BaseModel):
    employee_id: str
    role: str
    home_location_id: str
    employment_type: str
    weekly_hour_limit: int


class PeriodInfo(BaseModel):
    start: date
    end: date


class ShiftInfo(BaseModel):
    shift_id: str
    employee_id: str
    location_id: str
    date: date
    start: str
    end: str
    meal_minutes: int
    required_skill: str
    planned_hours: float


class PunchInfo(BaseModel):
    punch_id: str
    location_id: str
    punch_type: str
    time: str


class DayInfo(BaseModel):
    date: date
    scheduled: list[ShiftInfo]
    punches: list[PunchInfo]
    complete: bool
    worked_hours: float | None  # None when a punch is missing, because hours can't be trusted
    problems: list[str]


class WeekTotals(BaseModel):
    worked_hours_on_complete_days: float
    overtime_hours_owed: float
    days_with_missing_punches: int


class PaidHours(BaseModel):
    regular_hours: float
    overtime_hours: float


class Timesheet(BaseModel):
    employee: EmployeeInfo
    period: PeriodInfo
    days: list[DayInfo]
    week_totals: WeekTotals
    paid: PaidHours | None


class ExceptionRow(BaseModel):
    error_type: str
    employee_id: str
    date: date
    detail: str
    evidence_punch_ids: list[str]


class ExceptionList(BaseModel):
    location_id: str
    period: PeriodInfo
    error_type_filter: str | None
    total_found: int
    returned: int
    truncated: bool
    exceptions: list[ExceptionRow]


class RuleSet(BaseModel):
    daily_overtime_after_hours: float
    weekly_overtime_after_hours: float
    meal_break_required_if_worked_more_than_hours: float
    meal_break_min_minutes: int
    meal_break_must_start_within_hours: float
    min_rest_between_shifts_hours: float


class PayRulesInfo(BaseModel):
    location_id: str
    location_name: str
    site_type: str
    rules: RuleSet
    note: str


class CheckResult(BaseModel):
    check: str
    passed: bool


class SwapCheck(BaseModel):
    request_id: str
    shift: ShiftInfo
    requester_id: str
    taker_id: str
    recommendation: Literal["approve", "decline"]
    checks: list[CheckResult]
    reasons: list[str]


class CoverCandidate(BaseModel):
    employee_id: str
    role: str
    home_location_id: str
    hours_scheduled_that_week: float
    hours_left_under_limit: float


class CoverList(BaseModel):
    shift: ShiftInfo
    total_eligible: int
    returned: int
    candidates: list[CoverCandidate]


# ---------------------------------------------------------------- data holder

def _hours(minutes: float) -> float:
    return round(minutes / 60, 2)


def _shift_info(s: d.ScheduledShift) -> ShiftInfo:
    return ShiftInfo(
        shift_id=s.shift_id, employee_id=s.employee_id, location_id=s.location_id,
        date=s.date, start=s.start.isoformat(timespec="minutes"),
        end=s.end.isoformat(timespec="minutes"), meal_minutes=s.meal_minutes,
        required_skill=s.required_skill, planned_hours=_hours(s.worked_minutes),
    )


class WfmData:
    """Loads the phase 1 CSVs and rules once and answers the tool calls."""

    def __init__(self, data_dir: str | Path = d.DEFAULT_DATA_DIR,
                 rules_path: str | Path = DEFAULT_RULES_PATH):
        data_dir = Path(data_dir)
        self.rules_path = Path(rules_path)
        self.rules = load_rules(self.rules_path)
        self.employees = d.load_employees(data_dir)
        self.punches = d.load_punches(data_dir)
        self.schedules = d.load_schedules(data_dir)
        self.pay = d.load_pay_summary(data_dir)
        self.swaps = {r.request_id: r for r in d.load_swap_requests(data_dir)}
        with open(data_dir / "locations.csv", newline="", encoding="utf-8") as f:
            self.locations = {r["location_id"]: r for r in csv.DictReader(f)}
        self.masker = Masker.from_employees_csv(data_dir / "employees.csv")

        # Work out everything the rule engine knows once, up front.
        self.workdays = build_workdays(self.punches)
        self.findings: list[Finding] = run_all_checks(self.punches, self.employees, self.pay, self.rules)
        self.periods: list[date] = sorted({week_start(s.date) for s in self.schedules.values()})

        self.punches_by_day: dict[tuple[str, date], list[d.Punch]] = defaultdict(list)
        for p in self.punches:
            self.punches_by_day[(p.employee_id, p.shift_date)].append(p)
        for plist in self.punches_by_day.values():
            plist.sort(key=lambda p: p.timestamp)

    # ---------- input checks ----------

    def _period(self, period: str) -> tuple[date, date]:
        valid = ", ".join(p.isoformat() for p in self.periods)
        try:
            start = date.fromisoformat(period)
        except ValueError:
            raise ToolInputError(f"period must be a date like 2026-11-02 (a Monday). Valid periods: {valid}")
        if start not in self.periods:
            raise ToolInputError(f"period {period} is not a pay week in the data. "
                                 f"A period is the Monday a week starts. Valid periods: {valid}")
        return start, start + timedelta(days=6)

    def _location(self, location_id: str) -> str:
        if location_id not in self.rules or location_id not in self.locations:
            raise ToolInputError(f"unknown location {location_id!r}. Valid locations: {', '.join(sorted(self.locations))}")
        return location_id

    def _employee(self, employee_id: str) -> d.Employee:
        if employee_id not in self.employees:
            ids = sorted(self.employees)
            raise ToolInputError(f"unknown employee {employee_id!r}. Ids run from {ids[0]} to {ids[-1]}")
        return self.employees[employee_id]

    def _shift(self, shift_id: str) -> d.ScheduledShift:
        if shift_id not in self.schedules:
            ids = sorted(self.schedules)
            raise ToolInputError(f"unknown shift {shift_id!r}. Ids run from {ids[0]} to {ids[-1]}")
        return self.schedules[shift_id]

    # ---------- tools ----------

    def get_timesheet(self, employee_id: str, period: str) -> Timesheet:
        emp = self._employee(employee_id)
        start, end = self._period(period)
        rules = self.rules[emp.home_location_id]

        dates = sorted(
            {s.date for s in self.schedules.values() if s.employee_id == employee_id and start <= s.date <= end}
            | {dd for (e, dd) in self.punches_by_day if e == employee_id and start <= dd <= end}
        )
        days, complete_minutes, incomplete = [], [], 0
        for day in dates:
            wd = self.workdays.get((employee_id, day))
            complete = bool(wd and wd.complete)
            worked = wd.worked_minutes() if complete else None
            if complete:
                complete_minutes.append(worked)
            elif wd is not None:
                incomplete += 1
            days.append(DayInfo(
                date=day,
                scheduled=[_shift_info(s) for s in sorted(self.schedules.values(), key=lambda s: s.start)
                           if s.employee_id == employee_id and s.date == day],
                punches=[PunchInfo(punch_id=p.punch_id, location_id=p.location_id, punch_type=p.punch_type,
                                   time=p.timestamp.isoformat(timespec="minutes"))
                         for p in self.punches_by_day.get((employee_id, day), [])],
                complete=complete,
                worked_hours=_hours(worked) if worked is not None else None,
                problems=list(wd.problems) if wd else [],
            ))

        pay = self.pay.get((employee_id, start))
        result = Timesheet(
            employee=EmployeeInfo(employee_id=emp.employee_id, role=emp.role,
                                  home_location_id=emp.home_location_id,
                                  employment_type=emp.employment_type,
                                  weekly_hour_limit=emp.weekly_hour_limit),
            period=PeriodInfo(start=start, end=end),
            days=days,
            week_totals=WeekTotals(
                worked_hours_on_complete_days=_hours(sum(complete_minutes)),
                overtime_hours_owed=_hours(overtime_minutes(complete_minutes, rules)),
                days_with_missing_punches=incomplete,
            ),
            paid=PaidHours(regular_hours=pay.regular_hours, overtime_hours=pay.overtime_hours) if pay else None,
        )
        return self._masked(result)

    def _evidence(self, f: Finding) -> list[str]:
        """Punch ids a reader can check a finding against."""
        if f.error_type in WEEKLY_ERROR_TYPES:
            days = [f.date + timedelta(days=i) for i in range(7)]
        elif f.error_type == "short_rest":
            days = [f.date - timedelta(days=1), f.date]  # the shift before and the short-rest day
        else:
            days = [f.date]
        return [p.punch_id for day in days for p in self.punches_by_day.get((f.employee_id, day), [])]

    def list_exceptions(self, location_id: str, period: str, error_type: str | None = None,
                        limit: int = MAX_EXCEPTION_ROWS) -> ExceptionList:
        loc = self._location(location_id)
        start, end = self._period(period)
        if error_type is not None and error_type not in ERROR_TYPES:
            raise ToolInputError(f"unknown error_type {error_type!r}. Valid types: {', '.join(ERROR_TYPES)}")
        if not 1 <= limit <= MAX_EXCEPTION_ROWS:
            raise ToolInputError(f"limit must be between 1 and {MAX_EXCEPTION_ROWS}")

        rows = [
            f for f in self.findings
            if self.employees[f.employee_id].home_location_id == loc
            and start <= f.date <= end
            and (error_type is None or f.error_type == error_type)
        ]
        shown = rows[:limit]
        result = ExceptionList(
            location_id=loc, period=PeriodInfo(start=start, end=end), error_type_filter=error_type,
            total_found=len(rows), returned=len(shown), truncated=len(rows) > len(shown),
            exceptions=[ExceptionRow(error_type=f.error_type, employee_id=f.employee_id, date=f.date,
                                     detail=f.detail, evidence_punch_ids=self._evidence(f)) for f in shown],
        )
        return self._masked(result)

    def get_pay_rules(self, location_id: str) -> PayRulesInfo:
        loc = self._location(location_id)
        with open(self.rules_path, encoding="utf-8") as f:
            block = yaml.safe_load(f)["locations"][loc]
        meal = block["meal_break"]
        result = PayRulesInfo(
            location_id=loc,
            location_name=self.locations[loc]["name"],
            site_type=self.locations[loc]["site_type"],
            rules=RuleSet(
                daily_overtime_after_hours=block["daily_overtime_after_hours"],
                weekly_overtime_after_hours=block["weekly_overtime_after_hours"],
                meal_break_required_if_worked_more_than_hours=meal["required_if_worked_more_than_hours"],
                meal_break_min_minutes=meal["min_minutes"],
                meal_break_must_start_within_hours=meal["must_start_within_hours"],
                min_rest_between_shifts_hours=block["min_rest_between_shifts_hours"],
            ),
            note="Round demo numbers for synthetic data. Not legal advice and not any country's labour law.",
        )
        return self._masked(result)

    def check_swap(self, request_id: str) -> SwapCheck:
        if request_id not in self.swaps:
            ids = sorted(self.swaps)
            raise ToolInputError(f"unknown swap request {request_id!r}. Ids run from {ids[0]} to {ids[-1]}")
        req = self.swaps[request_id]
        res = run_swap_check(req, self.schedules, self.employees, self.rules)
        result = SwapCheck(
            request_id=req.request_id,
            shift=_shift_info(self.schedules[req.shift_id]),
            requester_id=req.requester_id,
            taker_id=req.taker_id,
            recommendation=res.decision,
            checks=[CheckResult(check=c, passed=res.passed[c]) for c in SWAP_CHECKS],
            reasons=res.reasons,
        )
        return self._masked(result)

    def find_cover(self, shift_id: str, limit: int = MAX_COVER_NAMES) -> CoverList:
        shift = self._shift(shift_id)
        if not 1 <= limit <= MAX_COVER_NAMES:
            raise ToolInputError(f"limit must be between 1 and {MAX_COVER_NAMES}")
        wk = week_start(shift.date)

        eligible = []
        for emp in self.employees.values():
            if emp.employee_id == shift.employee_id:
                continue
            req = d.SwapRequest("cover-check", shift_id, shift.employee_id, emp.employee_id)
            if run_swap_check(req, self.schedules, self.employees, self.rules).decision != "approve":
                continue
            week_min = sum(s.worked_minutes for s in self.schedules.values()
                           if s.employee_id == emp.employee_id and week_start(s.date) == wk)
            eligible.append((emp, week_min))

        # Same site first, then the people with the most room left in their week.
        eligible.sort(key=lambda x: (x[0].home_location_id != shift.location_id,
                                     x[1] - x[0].weekly_hour_limit * 60, x[0].employee_id))
        chosen = eligible[:limit]
        result = CoverList(
            shift=_shift_info(shift), total_eligible=len(eligible), returned=len(chosen),
            candidates=[CoverCandidate(
                employee_id=emp.employee_id, role=emp.role, home_location_id=emp.home_location_id,
                hours_scheduled_that_week=_hours(week_min),
                hours_left_under_limit=_hours(emp.weekly_hour_limit * 60 - week_min),
            ) for emp, week_min in chosen],
        )
        return self._masked(result)

    # ---------- masking ----------

    def _masked(self, model: BaseModel) -> BaseModel:
        """Run every string in the answer through the Masker, then re-check the shape."""
        return type(model).model_validate(self.masker.mask(model.model_dump(mode="json")))

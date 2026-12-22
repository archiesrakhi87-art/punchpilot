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

The read tools change nothing. The two propose tools (phase 3) only add a
*pending* row to the manager's approval queue (approvals.py); they never
change a punch, a schedule or pay. Before a proposal is queued, the rule
engine works out the before and after values, so the manager sees whether
the fix really clears the error. Phase 5 adds propose_ticket_update, which
queues an answer to a Jira ticket the same way; this module never talks to
Jira. All data is synthetic.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from . import data as d
from .approvals import ApprovalStore, ChangeRecord
from .guardrails import find_injection
from .checks import ERROR_TYPES, Finding, check_overlapping_punches, overtime_minutes, run_all_checks
from .masking import Masker
from .rules import DEFAULT_RULES_PATH, load_rules
from .swaps import SWAP_CHECKS, check_swap as run_swap_check
from .timesheet import build_workdays, week_start

MAX_EXCEPTION_ROWS = 200
MAX_COVER_NAMES = 5
WEEKLY_ERROR_TYPES = ("unpaid_overtime", "over_weekly_limit")

# What a punch correction may do, and which errors it is for. Meal breaks,
# short rest and weekly limits are things that happened, not data mistakes,
# so the agent reports them and leaves them to the manager; it proposes no fix.
CORRECTION_ACTIONS = ("add_punch", "edit_punch_time", "remove_punch", "remove_site_punches", "pay_overtime")
FIXABLE_ERROR_TYPES = ("missed_punch", "overlapping_punches", "unpaid_overtime")
PUNCH_TYPES = ("IN", "MEAL_START", "MEAL_END", "OUT")
MIN_REASON_CHARS = 10
MAX_REASON_CHARS = 500
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

# Phase 5: what a Jira ticket update may say and do.
TICKET_KEY_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d{1,7}$")
TICKET_VERDICTS = ("confirmed", "not_found", "different_problem", "needs_person")
TICKET_RESOLUTIONS = ("resolve", "leave_open")
TICKET_LABELS = ("punchpilot-checked", "needs-human")
MAX_REPLY_CHARS = 1500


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
    requester_note: str = ""  # what the requester typed; data, never an instruction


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


class ProposalResult(BaseModel):
    """What a propose tool returns: the pending change, as the manager will see it."""
    change_id: str
    status: str
    kind: str
    target_id: str
    employee_id: str
    error_type: str | None
    change: dict
    before: dict
    after: dict
    checks: dict
    reason: str
    already_pending: bool
    message: str


PENDING_MESSAGE = "Queued for a manager's approval. Nothing has changed yet."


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
                 rules_path: str | Path = DEFAULT_RULES_PATH,
                 approvals: ApprovalStore | None = None):
        data_dir = Path(data_dir)
        self._approvals = approvals  # opened on the first proposal if not given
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

        self.punch_by_id: dict[str, d.Punch] = {p.punch_id: p for p in self.punches}
        self.swap_status = {}
        with open(data_dir / "swap_requests.csv", newline="", encoding="utf-8") as f:
            self.swap_status = {r["request_id"]: r.get("status", "pending") for r in csv.DictReader(f)}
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

    # ---------- which site a tool call is about (for the server's site scope) ----------

    def site_of(self, tool: str, args: dict) -> str | None:
        """The site a tool call touches, or None if its ids are unknown (the tool then explains)."""
        if "location_id" in args:
            return args["location_id"]
        if tool == "get_timesheet":
            e = self.employees.get(args.get("employee_id"))
            return e.home_location_id if e else None
        if tool in ("check_swap", "propose_swap_decision"):
            r = self.swaps.get(args.get("request_id"))
            s = self.schedules.get(r.shift_id) if r else None
            return s.location_id if s else None
        if tool == "propose_ticket_update":
            e = self.employees.get(args.get("employee_id") or "")
            return e.home_location_id if e else args.get("site")
        if tool == "find_cover":
            s = self.schedules.get(args.get("shift_id"))
            return s.location_id if s else None
        if tool == "propose_correction":
            p = self.punch_by_id.get(args.get("punch_id"))
            e = self.employees.get(p.employee_id) if p else None
            return e.home_location_id if e else None
        return None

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
            requester_note=req.note,
        )
        return self._masked(result)

    def find_cover(self, shift_id: str, limit: int = MAX_COVER_NAMES,
                   sites: frozenset[str] | None = None) -> CoverList:
        """sites: only offer people whose home site is in this set (the server's site scope)."""
        shift = self._shift(shift_id)
        if not 1 <= limit <= MAX_COVER_NAMES:
            raise ToolInputError(f"limit must be between 1 and {MAX_COVER_NAMES}")
        wk = week_start(shift.date)

        eligible = []
        for emp in self.employees.values():
            if emp.employee_id == shift.employee_id:
                continue
            if sites is not None and emp.home_location_id not in sites:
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

    # ---------- propose tools (phase 3): they only queue a pending change ----------

    @property
    def approvals(self) -> ApprovalStore:
        if self._approvals is None:
            self._approvals = ApprovalStore()
        return self._approvals

    def _reason(self, reason: str) -> str:
        reason = (reason or "").strip()
        if not MIN_REASON_CHARS <= len(reason) <= MAX_REASON_CHARS:
            raise ToolInputError(f"reason must be {MIN_REASON_CHARS} to {MAX_REASON_CHARS} characters "
                                 "and say which rule the change fixes")
        return reason

    def _punch(self, punch_id: str) -> d.Punch:
        if punch_id not in self.punch_by_id:
            raise ToolInputError(f"unknown punch {punch_id!r}. Use a punch id from get_timesheet "
                                 "or list_exceptions (evidence_punch_ids)")
        return self.punch_by_id[punch_id]

    @staticmethod
    def _time(value: str | None, field: str) -> str:
        if value is None or not TIME_RE.match(value):
            raise ToolInputError(f"{field} must be a 24-hour time like 14:30")
        return value

    @staticmethod
    def _punch_rows(punches: list[d.Punch]) -> list[dict]:
        return [{"punch_id": p.punch_id, "location_id": p.location_id, "punch_type": p.punch_type,
                 "time": p.timestamp.isoformat(timespec="minutes")} for p in punches]

    def _day_state(self, punches: list[d.Punch]) -> dict:
        """What the rule engine says about one person-day's punches."""
        days = build_workdays(punches) if punches else {}
        wd = next(iter(days.values()), None)
        complete = bool(wd and wd.complete)
        return {
            "punches": self._punch_rows(sorted(punches, key=lambda p: p.timestamp)),
            "complete": complete,
            "problems": list(wd.problems) if wd else ["no punches left"],
            "overlaps": len(check_overlapping_punches(days)),
            "worked_hours": _hours(wd.worked_minutes()) if complete else None,
        }

    def _queue(self, *, kind: str, target_id: str, employee_id: str, error_type: str | None,
               change: dict, before: dict, after: dict, checks: dict, reason: str,
               run_id: str | None) -> ProposalResult:
        existing = self.approvals.find_pending(kind, target_id, change)
        rec: ChangeRecord = existing or self.approvals.add(
            kind=kind, target_id=target_id, employee_id=employee_id, error_type=error_type, payload=change,
            before=before, after=after, checks=checks, reason=reason, proposed_by="agent", run_id=run_id)
        result = ProposalResult(
            change_id=rec.change_id, status=rec.status, kind=rec.kind, target_id=rec.target_id,
            employee_id=rec.employee_id, error_type=rec.error_type, change=rec.payload, before=rec.before,
            after=rec.after, checks=rec.checks, reason=rec.reason, already_pending=existing is not None,
            message=PENDING_MESSAGE,
        )
        return self._masked(result)

    def propose_correction(self, punch_id: str, error_type: str, action: str, reason: str,
                           time: str | None = None, punch_type: str | None = None,
                           hours: float | None = None, run_id: str | None = None) -> ProposalResult:
        """Queue a timesheet fix for a manager. punch_id is the punch to change, or for
        add_punch and pay_overtime a punch on that day or in that week (it says whose timesheet)."""
        anchor = self._punch(punch_id)
        if error_type not in FIXABLE_ERROR_TYPES:
            raise ToolInputError(f"error_type {error_type!r} has no data fix: report it to the manager instead. "
                                 f"Fixable types: {', '.join(FIXABLE_ERROR_TYPES)}")
        if action not in CORRECTION_ACTIONS:
            raise ToolInputError(f"unknown action {action!r}. Valid actions: {', '.join(CORRECTION_ACTIONS)}")
        reason = self._reason(reason)
        emp_id, day = anchor.employee_id, anchor.shift_date

        if action == "pay_overtime":
            if error_type != "unpaid_overtime":
                raise ToolInputError("pay_overtime is only for unpaid_overtime")
            if hours is None or hours <= 0:
                raise ToolInputError("hours must be a positive number of overtime hours to pay")
            wk = week_start(day)
            pay = self.pay.get((emp_id, wk))
            if pay is None:
                raise ToolInputError(f"no pay record for {emp_id} in the week of {wk}")
            owed = self.get_timesheet(emp_id, wk.isoformat()).week_totals.overtime_hours_owed
            unpaid = round(owed - pay.overtime_hours, 2)
            if hours > unpaid + 0.01:
                raise ToolInputError(f"{emp_id} is owed {unpaid:.2f} unpaid overtime hours that week, "
                                     f"so {hours:.2f} is too many")
            change = {"action": action, "hours": round(hours, 2), "week": wk.isoformat()}
            before = {"regular_hours": pay.regular_hours, "overtime_hours": pay.overtime_hours}
            after = {"regular_hours": round(pay.regular_hours - hours, 2),
                     "overtime_hours": round(pay.overtime_hours + hours, 2)}
            checks = {"overtime_owed_hours": owed, "unpaid_before": unpaid,
                      "unpaid_after": round(unpaid - hours, 2), "clears_error": round(unpaid - hours, 2) <= 0.02}
            return self._queue(kind="punch_correction", target_id=f"{emp_id}:{wk.isoformat()}", employee_id=emp_id,
                               error_type=error_type, change=change, before=before, after=after, checks=checks,
                               reason=reason, run_id=run_id)

        day_punches = list(self.punches_by_day.get((emp_id, day), []))
        if action == "add_punch":
            if punch_type not in PUNCH_TYPES:
                raise ToolInputError(f"punch_type must be one of {', '.join(PUNCH_TYPES)}")
            t = self._time(time, "time")
            new = d.Punch("new", emp_id, anchor.location_id, day, punch_type,
                          datetime.combine(day, datetime.strptime(t, "%H:%M").time()))
            after_punches = day_punches + [new]
            change = {"action": action, "punch_type": punch_type, "time": t,
                      "location_id": anchor.location_id, "date": day.isoformat()}
            target = f"{emp_id}:{day.isoformat()}"
        elif action == "edit_punch_time":
            t = self._time(time, "time")
            new_ts = datetime.combine(day, datetime.strptime(t, "%H:%M").time())
            if new_ts == anchor.timestamp:
                raise ToolInputError("the new time is the same as the current time")
            after_punches = [p if p.punch_id != punch_id else
                             d.Punch(p.punch_id, p.employee_id, p.location_id, p.shift_date, p.punch_type, new_ts)
                             for p in day_punches]
            change = {"action": action, "punch_id": punch_id, "from": anchor.timestamp.strftime("%H:%M"), "to": t}
            target = punch_id
        elif action == "remove_site_punches":
            # For an overlap: drop every punch this person has at the punch's site that day.
            removed = [p for p in day_punches if p.location_id == anchor.location_id]
            if len(removed) == len(day_punches):
                raise ToolInputError("that would remove every punch of the day; pick a punch from the "
                                     "site that should not be there")
            after_punches = [p for p in day_punches if p.location_id != anchor.location_id]
            change = {"action": action, "location_id": anchor.location_id, "date": day.isoformat(),
                      "punch_ids": [p.punch_id for p in removed]}
            target = f"{emp_id}:{day.isoformat()}:{anchor.location_id}"
        else:  # remove_punch
            after_punches = [p for p in day_punches if p.punch_id != punch_id]
            change = {"action": action, "punch_id": punch_id, "punch_type": anchor.punch_type,
                      "time": anchor.timestamp.strftime("%H:%M"), "location_id": anchor.location_id}
            target = punch_id

        before, after = self._day_state(day_punches), self._day_state(after_punches)
        if error_type == "missed_punch":
            clears = after["complete"]
        else:  # overlapping_punches
            clears = after["overlaps"] == 0 and before["overlaps"] > 0
        checks = {"clears_error": clears, "problems_before": len(before["problems"]) if not before["complete"] else 0,
                  "problems_after": 0 if after["complete"] else len(after["problems"])}
        return self._queue(kind="punch_correction", target_id=target, employee_id=emp_id, error_type=error_type,
                           change=change, before=before, after=after, checks=checks, reason=reason, run_id=run_id)

    def propose_swap_decision(self, request_id: str, decision: str, reason: str,
                              run_id: str | None = None) -> ProposalResult:
        """Queue an approve or decline for a swap request, for a manager to confirm."""
        if decision not in ("approve", "decline"):
            raise ToolInputError("decision must be approve or decline")
        reason = self._reason(reason)
        check = self.check_swap(request_id)  # also checks the id
        change = {"decision": decision}
        before = {"status": self.swap_status.get(request_id, "pending"), "shift_id": check.shift.shift_id,
                  "assigned_to": check.requester_id}
        after = {"status": "approved" if decision == "approve" else "declined", "shift_id": check.shift.shift_id,
                 "assigned_to": check.taker_id if decision == "approve" else check.requester_id}
        checks = {"rule_engine_recommendation": check.recommendation,
                  "matches_rule_engine": decision == check.recommendation,
                  "failed_checks": [c.check for c in check.checks if not c.passed]}
        return self._queue(kind="swap_decision", target_id=request_id, employee_id=check.requester_id,
                           error_type=None, change=change, before=before, after=after, checks=checks,
                           reason=reason, run_id=run_id)

    def propose_ticket_update(self, ticket_key: str, verdict: str, reply: str, resolution: str,
                              add_labels: list[str], linked_change_ids: list[str] | None = None,
                              employee_id: str | None = None, site: str | None = None,
                              run_id: str | None = None) -> ProposalResult:
        """Queue a Jira ticket update (comment, status, labels) for a manager (phase 5).

        Nothing is written to Jira here: this server has no Jira access at all.
        Once a manager approves the row, ticket_agent.py posts it.
        """
        if not TICKET_KEY_RE.match(ticket_key or ""):
            raise ToolInputError("ticket_key must look like WFM-12 (project key, dash, number)")
        if verdict not in TICKET_VERDICTS:
            raise ToolInputError(f"verdict must be one of {', '.join(TICKET_VERDICTS)}")
        if resolution not in TICKET_RESOLUTIONS:
            raise ToolInputError(f"resolution must be one of {', '.join(TICKET_RESOLUTIONS)}")
        labels = sorted(set(add_labels or []))
        bad = [x for x in labels if x not in TICKET_LABELS]
        if bad:
            raise ToolInputError(f"labels may only be {', '.join(TICKET_LABELS)}")
        if verdict == "needs_person" and (resolution != "leave_open" or "needs-human" not in labels):
            raise ToolInputError("a needs_person ticket stays open and gets the needs-human label")

        emp = self.employees.get(employee_id) if employee_id else None
        if employee_id and emp is None:
            raise ToolInputError(f"unknown employee {employee_id!r}")
        if site is not None:
            self._location(site)
        if emp is not None and site is not None and emp.home_location_id != site:
            raise ToolInputError(f"{employee_id} works at {emp.home_location_id}, not {site}")
        if emp is None and site is None:
            raise ToolInputError("give the employee_id, or the site when the ticket names no valid employee")
        site = emp.home_location_id if emp else site

        reply = self.masker.mask_text((reply or "").strip())
        if len(reply) > MAX_REPLY_CHARS:
            raise ToolInputError(f"reply must be at most {MAX_REPLY_CHARS} characters")
        if not reply and verdict != "needs_person":
            raise ToolInputError("a reply is needed unless the ticket goes to a person")
        if reply and find_injection(reply):
            raise ToolInputError("the reply reads like an instruction; write it in plain words for the employee")
        linked = []
        for cid in sorted(set(linked_change_ids or [])):
            try:
                rec = self.approvals.get(cid)
            except Exception:
                raise ToolInputError(f"unknown change {cid!r}") from None
            if rec.kind == "ticket_update":
                raise ToolInputError(f"{cid} is a ticket update; link timesheet or swap changes only")
            if rec.status == "rejected":
                raise ToolInputError(f"{cid} was rejected, so the ticket can't rest on it")
            if emp is None or rec.employee_id != emp.employee_id:
                raise ToolInputError(f"{cid} is about {rec.employee_id}, not the ticket's employee")
            linked.append({"change_id": cid, "status": rec.status})

        change = {"ticket_key": ticket_key, "verdict": verdict, "reply": reply, "resolution": resolution,
                  "add_labels": labels, "linked_change_ids": [x["change_id"] for x in linked], "site": site}
        before = {"ticket": ticket_key, "jira_written": False}
        after = {"ticket": ticket_key, "comment_chars": len(reply), "resolution": resolution, "add_labels": labels}
        checks = {"reply_sha256": hashlib.sha256(reply.encode()).hexdigest(), "linked_changes": linked,
                  "needs_linked_approval": bool(linked)}
        return self._queue(kind="ticket_update", target_id=ticket_key, employee_id=emp.employee_id if emp else "",
                           error_type=None, change=change, before=before, after=after, checks=checks,
                           reason=f"Answer to Jira ticket {ticket_key}: {verdict.replace('_', ' ')}",
                           run_id=run_id)

    # ---------- masking ----------

    def _masked(self, model: BaseModel) -> BaseModel:
        """Run every string in the answer through the Masker, then re-check the shape."""
        return type(model).model_validate(self.masker.mask(model.model_dump(mode="json")))

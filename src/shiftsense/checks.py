"""The six timesheet checks. Plain Python and exact maths, no AI.

Each check returns a list of Finding objects. A finding names the error
type, the person and the date (for weekly checks, the Monday of the week).

Days with a missing punch are reported once as "missed_punch" and then left
out of the hour-based checks, because their hours cannot be trusted.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .data import Employee, PayRecord, Punch
from .rules import PayRules
from .timesheet import WorkDay, build_workdays, week_start

ERROR_TYPES = (
    "missed_punch",
    "overlapping_punches",
    "unpaid_overtime",
    "missed_meal_break",
    "short_rest",
    "over_weekly_limit",
)

# Payroll stores hours with 2 decimals, so allow a little rounding.
PAY_TOLERANCE_HOURS = 0.02


@dataclass(frozen=True)
class Finding:
    error_type: str
    employee_id: str
    date: date  # the day, or the Monday of the week for weekly checks
    detail: str

    @property
    def key(self) -> tuple[str, str, date]:
        return (self.error_type, self.employee_id, self.date)


def _hours(minutes: int) -> str:
    return f"{minutes / 60:.2f}h"


# ---------- overtime maths, shared by the checks and the tests ----------

def overtime_minutes(daily_worked: list[int], rules: PayRules) -> int:
    """Overtime for one week.

    1. Daily overtime: minutes past 8 hours on each day.
    2. Weekly overtime: the remaining regular minutes past 48 hours.
    """
    daily_ot = sum(max(0, m - rules.daily_overtime_after_min) for m in daily_worked)
    regular = sum(daily_worked) - daily_ot
    weekly_ot = max(0, regular - rules.weekly_overtime_after_min)
    return daily_ot + weekly_ot


# ---------- the six checks ----------

def check_missed_punches(days: dict[tuple[str, date], WorkDay]) -> list[Finding]:
    return [
        Finding("missed_punch", d.employee_id, d.date, "; ".join(d.problems))
        for d in days.values()
        if d.problems
    ]


def check_overlapping_punches(days: dict[tuple[str, date], WorkDay]) -> list[Finding]:
    out = []
    for d in days.values():
        sessions = sorted(d.sessions, key=lambda s: s.start)
        for prev, cur in zip(sessions, sessions[1:]):
            if cur.start < prev.end:
                out.append(Finding(
                    "overlapping_punches", d.employee_id, d.date,
                    f"clocked in at {cur.location_id} {cur.start:%H:%M}-{cur.end:%H:%M} "
                    f"while still clocked in at {prev.location_id} {prev.start:%H:%M}-{prev.end:%H:%M}",
                ))
                break  # one finding per day is enough
    return out


def check_meal_breaks(days, employees: dict[str, Employee], rules: dict[str, PayRules]) -> list[Finding]:
    out = []
    for d in days.values():
        if not d.complete:
            continue
        r = rules[employees[d.employee_id].home_location_id]
        worked = d.worked_minutes()
        if worked <= r.meal_required_if_worked_more_than_min:
            continue  # short day, no meal break needed

        first_in = d.first_in
        good = [
            (start, end) for start, end in d.meals
            if (end - start).total_seconds() / 60 >= r.meal_min_minutes
            and (start - first_in).total_seconds() / 60 <= r.meal_must_start_within_min
        ]
        if good:
            continue

        if not d.meals:
            why = "no meal break"
        else:
            start, end = d.meals[0]
            length = int((end - start).total_seconds() // 60)
            starts_after = int((start - first_in).total_seconds() // 60)
            if length < r.meal_min_minutes:
                why = f"meal break only {length} min"
            else:
                why = f"meal break started {_hours(starts_after)} after clock-in"
        out.append(Finding("missed_meal_break", d.employee_id, d.date,
                           f"worked {_hours(worked)} with {why}"))
    return out


def check_short_rest(days, employees: dict[str, Employee], rules: dict[str, PayRules]) -> list[Finding]:
    out = []
    by_person: dict[str, list[WorkDay]] = defaultdict(list)
    for d in days.values():
        if d.complete:
            by_person[d.employee_id].append(d)

    for emp, person_days in by_person.items():
        r = rules[employees[emp].home_location_id]
        person_days.sort(key=lambda d: d.date)
        for prev, cur in zip(person_days, person_days[1:]):
            gap = int((cur.first_in - prev.last_out).total_seconds() // 60)
            if gap < r.min_rest_min:
                out.append(Finding(
                    "short_rest", emp, cur.date,
                    f"only {_hours(gap)} rest after the shift that ended {prev.last_out:%Y-%m-%d %H:%M}",
                ))
    return out


def _weekly_minutes(days) -> dict[tuple[str, date], list[int]]:
    """{(employee_id, week_start): [worked minutes per complete day]}"""
    weeks: dict[tuple[str, date], list[int]] = defaultdict(list)
    for d in days.values():
        if d.complete:
            weeks[(d.employee_id, week_start(d.date))].append(d.worked_minutes())
    return weeks


def check_unpaid_overtime(days, pay: dict[tuple[str, date], PayRecord],
                          employees: dict[str, Employee], rules: dict[str, PayRules]) -> list[Finding]:
    out = []
    for (emp, wk), minutes in _weekly_minutes(days).items():
        r = rules[employees[emp].home_location_id]
        owed = overtime_minutes(minutes, r) / 60
        paid = pay[(emp, wk)].overtime_hours if (emp, wk) in pay else 0.0
        if owed - paid > PAY_TOLERANCE_HOURS:
            out.append(Finding("unpaid_overtime", emp, wk,
                               f"overtime owed {owed:.2f}h but paid {paid:.2f}h"))
    return out


def check_weekly_hour_limit(days, employees: dict[str, Employee]) -> list[Finding]:
    out = []
    for (emp, wk), minutes in _weekly_minutes(days).items():
        limit = employees[emp].weekly_hour_limit
        total = sum(minutes)
        if total > limit * 60:
            out.append(Finding("over_weekly_limit", emp, wk,
                               f"worked {_hours(total)} against a {limit}h weekly limit"))
    return out


def run_all_checks(punches: list[Punch], employees: dict[str, Employee],
                   pay: dict[tuple[str, date], PayRecord], rules: dict[str, PayRules]) -> list[Finding]:
    """Run every check and return all findings, sorted for easy reading."""
    days = build_workdays(punches)
    findings = (
        check_missed_punches(days)
        + check_overlapping_punches(days)
        + check_unpaid_overtime(days, pay, employees, rules)
        + check_meal_breaks(days, employees, rules)
        + check_short_rest(days, employees, rules)
        + check_weekly_hour_limit(days, employees)
    )
    return sorted(findings, key=lambda f: (f.error_type, f.employee_id, f.date))

"""Check a shift swap request against the rules, using the planned schedule.

The person taking the shift ("taker") must pass four checks:
  availability  - not already scheduled that day
  skill         - has the skill the shift needs
  weekly_limit  - stays within their weekly hour limit
  rest          - keeps at least 11 hours off before and after the shift
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from .data import Employee, ScheduledShift, SwapRequest
from .rules import PayRules
from .timesheet import week_start

# Checks run in this order; the first failure is the reason we report.
SWAP_CHECKS = ("availability", "skill", "weekly_limit", "rest")


@dataclass
class SwapResult:
    request_id: str
    decision: str              # "approve" or "decline"
    passed: dict[str, bool]    # check name -> pass/fail
    reasons: list[str]         # plain-words reason per failed check

    @property
    def failed(self) -> list[str]:
        return [c for c in SWAP_CHECKS if not self.passed[c]]


def check_swap(req: SwapRequest, schedules: dict[str, ScheduledShift],
               employees: dict[str, Employee], rules: dict[str, PayRules]) -> SwapResult:
    shift = schedules[req.shift_id]
    taker = employees[req.taker_id]
    r = rules[shift.location_id]
    taker_shifts = [s for s in schedules.values() if s.employee_id == taker.employee_id]

    passed: dict[str, bool] = {}
    reasons: list[str] = []

    # 1. availability
    same_day = [s for s in taker_shifts if s.date == shift.date]
    passed["availability"] = not same_day
    if same_day:
        reasons.append(f"{taker.employee_id} already works {same_day[0].start:%H:%M}-{same_day[0].end:%H:%M} that day")

    # 2. skill
    passed["skill"] = shift.required_skill in taker.skills
    if not passed["skill"]:
        reasons.append(f"{taker.employee_id} does not have the '{shift.required_skill}' skill")

    # 3. weekly hour limit
    wk = week_start(shift.date)
    week_min = sum(s.worked_minutes for s in taker_shifts if week_start(s.date) == wk)
    new_total = week_min + shift.worked_minutes
    passed["weekly_limit"] = new_total <= taker.weekly_hour_limit * 60
    if not passed["weekly_limit"]:
        reasons.append(f"{taker.employee_id} would reach {new_total / 60:.1f}h against a {taker.weekly_hour_limit}h limit")

    # 4. rest before and after
    passed["rest"] = True
    for s in taker_shifts:
        if s.date == shift.date - timedelta(days=1):
            gap = (shift.start - s.end).total_seconds() / 60
        elif s.date == shift.date + timedelta(days=1):
            gap = (s.start - shift.end).total_seconds() / 60
        else:
            continue
        if gap < r.min_rest_min:
            passed["rest"] = False
            reasons.append(f"{taker.employee_id} would have only {gap / 60:.1f}h rest next to the shift on {s.date}")

    decision = "approve" if all(passed.values()) else "decline"
    return SwapResult(req.request_id, decision, passed, reasons)

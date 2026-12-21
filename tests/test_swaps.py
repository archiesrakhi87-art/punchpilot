"""Hand-made swap cases, one per check."""
from datetime import date, datetime, timedelta

import pytest

from conftest import emp
from punchpilot.data import ScheduledShift, SwapRequest
from punchpilot.swaps import check_swap


def shift(sid, employee_id, day, start, skill="cashier"):
    s = datetime.fromisoformat(f"{day}T{start}")
    return ScheduledShift(sid, employee_id, "L1", date.fromisoformat(day), s,
                          s + timedelta(minutes=510), 30, skill)


@pytest.fixture
def base():
    employees = {"A": emp("A"), "B": emp("B", limit=24)}
    schedules = {"S1": shift("S1", "A", "2026-11-04", "06:00")}
    return employees, schedules


def decide(employees, schedules, rules):
    return check_swap(SwapRequest("R1", "S1", "A", "B"), schedules, employees, rules)


def test_approve_when_everything_passes(base, rules):
    res = decide(*base, rules)
    assert res.decision == "approve" and res.failed == []


def test_decline_when_taker_already_works_that_day(base, rules):
    employees, schedules = base
    schedules["S2"] = shift("S2", "B", "2026-11-04", "13:30")
    assert decide(employees, schedules, rules).failed == ["availability"]


def test_decline_when_taker_lacks_skill(base, rules):
    employees, schedules = base
    employees["B"] = emp("B", limit=24, skills=("stocking",))
    assert decide(employees, schedules, rules).failed == ["skill"]


def test_decline_when_taker_goes_over_weekly_limit(base, rules):
    employees, schedules = base
    for i, day in enumerate(["2026-11-02", "2026-11-06", "2026-11-07"]):  # 24h already
        schedules[f"X{i}"] = shift(f"X{i}", "B", day, "06:00")
    assert decide(employees, schedules, rules).failed == ["weekly_limit"]


def test_decline_when_taker_gets_short_rest(base, rules):
    employees, schedules = base
    schedules["S2"] = shift("S2", "B", "2026-11-03", "13:30")  # ends 22:00, swap starts 06:00
    assert decide(employees, schedules, rules).failed == ["rest"]

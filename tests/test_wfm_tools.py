"""The logic behind each wfm-mcp tool, tested on the committed data (seed 42).

These tests need only the CSVs in data/, not the data generator.
"""
import csv
import json
from datetime import date, timedelta

import pytest
import yaml

from shiftsense.checks import ERROR_TYPES, Finding
from shiftsense.data import DEFAULT_DATA_DIR, load_answer_key
from shiftsense.rules import DEFAULT_RULES_PATH
from shiftsense.swaps import check_swap as engine_check_swap
from shiftsense.wfm_tools import MAX_COVER_NAMES, ToolInputError, WfmData


@pytest.fixture(scope="module")
def wfm():
    return WfmData()


@pytest.fixture(scope="module")
def answer_key():
    return load_answer_key(DEFAULT_DATA_DIR)


# ---------- get_timesheet ----------

def test_timesheet_shows_one_week_for_one_person(wfm):
    ts = wfm.get_timesheet("E010", "2026-11-02")
    assert ts.employee.employee_id == "E010"
    assert ts.period.start == date(2026, 11, 2) and ts.period.end == date(2026, 11, 8)
    assert ts.days and all(ts.period.start <= day.date <= ts.period.end for day in ts.days)
    punch_ids = {p.punch_id for day in ts.days for p in day.punches}
    expected = {p.punch_id for p in wfm.punches
                if p.employee_id == "E010" and date(2026, 11, 2) <= p.shift_date <= date(2026, 11, 8)}
    assert punch_ids == expected
    assert all(s.employee_id == "E010" for day in ts.days for s in day.scheduled)


def test_timesheet_marks_missed_punch_days_as_incomplete(wfm, answer_key):
    row = next(r for r in answer_key if r["error_type"] == "missed_punch")
    day = date.fromisoformat(row["date"])
    period = (day - timedelta(days=day.weekday())).isoformat()
    ts = wfm.get_timesheet(row["employee_id"], period)
    entry = next(dd for dd in ts.days if dd.date == day)
    assert entry.complete is False
    assert entry.worked_hours is None
    assert entry.problems
    assert ts.week_totals.days_with_missing_punches >= 1


def test_timesheet_totals_match_pay_on_a_clean_week(wfm):
    ts = wfm.get_timesheet("E010", "2026-11-02")
    assert ts.paid is not None
    assert ts.week_totals.overtime_hours_owed == pytest.approx(ts.paid.overtime_hours, abs=0.02)


@pytest.mark.parametrize("employee_id, period", [
    ("E999", "2026-11-02"),   # no such person
    ("E010", "2026-11-03"),   # a Tuesday, not the Monday a week starts
    ("E010", "2025-01-06"),   # a Monday outside the data
    ("E010", "not-a-date"),
])
def test_timesheet_rejects_bad_input(wfm, employee_id, period):
    with pytest.raises(ToolInputError):
        wfm.get_timesheet(employee_id, period)


# ---------- list_exceptions ----------

def test_exceptions_across_all_sites_and_weeks_equal_the_answer_key(wfm, answer_key):
    found = set()
    for loc in wfm.locations:
        for period in wfm.periods:
            result = wfm.list_exceptions(loc, period.isoformat())
            assert not result.truncated
            found |= {(r.error_type, r.employee_id, loc, r.date.isoformat()) for r in result.exceptions}
    planted = {(r["error_type"], r["employee_id"], r["location_id"], r["date"]) for r in answer_key}
    assert len(planted) == 120
    assert found == planted


def test_exceptions_filter_by_error_type(wfm):
    result = wfm.list_exceptions("L1", "2026-11-02", error_type="missed_meal_break")
    assert result.exceptions
    assert {r.error_type for r in result.exceptions} == {"missed_meal_break"}


def test_exceptions_limit_truncates(wfm):
    full = wfm.list_exceptions("L1", "2026-11-02")
    assert full.total_found > 1
    one = wfm.list_exceptions("L1", "2026-11-02", limit=1)
    assert one.returned == 1 and one.truncated and one.total_found == full.total_found


def test_exceptions_cite_the_persons_own_punches(wfm):
    by_id = {p.punch_id: p for p in wfm.punches}
    for loc in wfm.locations:
        for row in wfm.list_exceptions(loc, "2026-11-09").exceptions:
            assert row.evidence_punch_ids, row
            assert all(by_id[pid].employee_id == row.employee_id for pid in row.evidence_punch_ids)


@pytest.mark.parametrize("kwargs", [
    {"location_id": "L9", "period": "2026-11-02"},
    {"location_id": "L1", "period": "2026-11-04"},
    {"location_id": "L1", "period": "2026-11-02", "error_type": "late_arrival"},
    {"location_id": "L1", "period": "2026-11-02", "limit": 0},
    {"location_id": "L1", "period": "2026-11-02", "limit": 201},
])
def test_exceptions_reject_bad_input(wfm, kwargs):
    with pytest.raises(ToolInputError):
        wfm.list_exceptions(**kwargs)


# ---------- get_pay_rules ----------

def test_pay_rules_match_the_yaml_file(wfm):
    with open(DEFAULT_RULES_PATH, encoding="utf-8") as f:
        block = yaml.safe_load(f)["locations"]["L2"]
    info = wfm.get_pay_rules("L2")
    assert info.location_name == "Northgate Warehouse"
    assert info.rules.daily_overtime_after_hours == block["daily_overtime_after_hours"]
    assert info.rules.weekly_overtime_after_hours == block["weekly_overtime_after_hours"]
    assert info.rules.meal_break_min_minutes == block["meal_break"]["min_minutes"]
    assert info.rules.min_rest_between_shifts_hours == block["min_rest_between_shifts_hours"]
    assert "not legal advice" in info.note.lower()


def test_pay_rules_reject_unknown_site(wfm):
    with pytest.raises(ToolInputError):
        wfm.get_pay_rules("L4")


# ---------- check_swap ----------

def test_every_swap_matches_the_answer_key(wfm):
    key = {r["request_id"]: r for r in load_answer_key(DEFAULT_DATA_DIR, "answer_key_swaps.csv")}
    assert len(key) == 40
    for request_id, k in key.items():
        result = wfm.check_swap(request_id)
        failed = [c.check for c in result.checks if not c.passed]
        assert result.recommendation == k["expected_decision"], request_id
        assert failed == ([k["expected_failed_check"]] if k["expected_failed_check"] else []), request_id
        assert bool(result.reasons) == bool(failed)


def test_swap_rejects_unknown_request(wfm):
    with pytest.raises(ToolInputError):
        wfm.check_swap("R999")


# ---------- find_cover ----------

def test_cover_candidates_all_pass_every_check(wfm):
    from shiftsense.data import SwapRequest
    for shift_id in ["S0001", "S0300", "S0698", "S1000"]:
        shift = wfm.schedules[shift_id]
        result = wfm.find_cover(shift_id)
        assert result.returned <= MAX_COVER_NAMES
        assert result.returned == min(result.total_eligible, MAX_COVER_NAMES)
        for c in result.candidates:
            assert c.employee_id != shift.employee_id
            req = SwapRequest("t", shift_id, shift.employee_id, c.employee_id)
            assert engine_check_swap(req, wfm.schedules, wfm.employees, wfm.rules).decision == "approve"
            assert c.hours_left_under_limit >= shift.worked_minutes / 60


def test_cover_lists_same_site_people_first(wfm):
    for shift_id in ["S0001", "S0300", "S0698", "S1000"]:
        result = wfm.find_cover(shift_id)
        same_site = [c.home_location_id == result.shift.location_id for c in result.candidates]
        assert same_site == sorted(same_site, reverse=True)


def test_cover_limit(wfm):
    assert wfm.find_cover("S0300", limit=1).returned <= 1
    for bad in (0, 6):
        with pytest.raises(ToolInputError):
            wfm.find_cover("S0300", limit=bad)
    with pytest.raises(ToolInputError):
        wfm.find_cover("S9999")


# ---------- masking on every answer ----------

def _personal_values():
    with open(DEFAULT_DATA_DIR / "employees.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [v.lower() for r in rows for v in (r["name"], r["email"], r["phone"])]


def test_no_name_email_or_phone_in_any_answer(wfm):
    answers = []
    for loc in wfm.locations:
        answers.append(wfm.get_pay_rules(loc))
        answers += [wfm.list_exceptions(loc, p.isoformat()) for p in wfm.periods]
    answers += [wfm.get_timesheet(e, p.isoformat()) for e in wfm.employees for p in wfm.periods[:1]]
    answers += [wfm.check_swap(r) for r in wfm.swaps]
    answers += [wfm.find_cover(s) for s in list(wfm.schedules)[::100]]
    text = " ".join(a.model_dump_json() for a in answers).lower()
    leaks = [v for v in _personal_values() if v in text]
    assert leaks == []


def test_masker_catches_a_name_that_slips_into_a_detail():
    wfm = WfmData()
    with open(DEFAULT_DATA_DIR / "employees.csv", newline="", encoding="utf-8") as f:
        first = next(csv.DictReader(f))
    f0 = wfm.findings[0]
    loc = wfm.employees[f0.employee_id].home_location_id
    period = (f0.date - timedelta(days=f0.date.weekday())).isoformat()
    wfm.findings[0] = Finding(f0.error_type, f0.employee_id, f0.date,
                              f"note from {first['name']} ({first['email']}, {first['phone']})")
    rows = wfm.list_exceptions(loc, period).exceptions
    detail = next(r.detail for r in rows if r.employee_id == f0.employee_id and r.date == f0.date
                  and r.error_type == f0.error_type)
    assert first["name"] not in detail and first["email"] not in detail and first["phone"] not in detail
    assert first["employee_id"] in detail

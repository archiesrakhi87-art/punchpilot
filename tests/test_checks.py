"""Small hand-made cases: one clean case and one broken case per check."""
from datetime import date

from conftest import clean_day, emp, punches
from punchpilot.checks import overtime_minutes, run_all_checks
from punchpilot.data import PayRecord
from punchpilot.timesheet import build_workdays

MON = date(2026, 11, 2)


def run(ps, rules, employees=None, pay=None):
    employees = employees or {"E1": emp()}
    return run_all_checks(ps, employees, pay or {}, rules)


def types(findings):
    return [f.error_type for f in findings]


def test_clean_day_has_no_findings(rules):
    assert run(clean_day(), rules) == []


def test_worked_minutes_subtracts_the_meal():
    day = build_workdays(clean_day())[("E1", MON)]
    assert day.worked_minutes() == 480


# --- missed punch ---

def test_missing_out_punch(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("MEAL_START", "10:00"), ("MEAL_END", "10:30"))
    assert types(run(ps, rules)) == ["missed_punch"]


def test_missing_in_punch(rules):
    ps = punches("E1", "2026-11-02", ("MEAL_START", "10:00"), ("MEAL_END", "10:30"), ("OUT", "14:30"))
    assert types(run(ps, rules)) == ["missed_punch"]


# --- overlapping punches ---

def test_overlap_at_two_sites(rules):
    ps = clean_day() + punches("E1", "2026-11-02", ("IN", "07:00", "L2"), ("OUT", "08:30", "L2"))
    assert types(run(ps, rules)) == ["overlapping_punches"]


def test_back_to_back_sessions_do_not_overlap(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("OUT", "09:00"),
                 ("IN", "09:00", "L2"), ("OUT", "11:00", "L2"))
    assert run(ps, rules) == []


# --- meal break ---

def test_no_meal_on_long_day(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("OUT", "14:00"))
    assert types(run(ps, rules)) == ["missed_meal_break"]


def test_short_meal(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("MEAL_START", "10:00"),
                 ("MEAL_END", "10:15"), ("OUT", "14:15"))
    assert types(run(ps, rules)) == ["missed_meal_break"]


def test_late_meal(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("MEAL_START", "11:30"),
                 ("MEAL_END", "12:00"), ("OUT", "14:30"))
    assert types(run(ps, rules)) == ["missed_meal_break"]


def test_short_day_needs_no_meal(rules):
    ps = punches("E1", "2026-11-02", ("IN", "06:00"), ("OUT", "11:00"))  # exactly 5 hours
    assert run(ps, rules) == []


# --- rest between shifts ---

def test_short_rest_after_late_shift(rules):
    ps = punches("E1", "2026-11-02", ("IN", "13:30"), ("MEAL_START", "17:30"),
                 ("MEAL_END", "18:00"), ("OUT", "22:00")) + clean_day(day="2026-11-03")
    found = run(ps, rules)
    assert types(found) == ["short_rest"]
    assert found[0].date == date(2026, 11, 3)


def test_exactly_11_hours_rest_is_fine(rules):
    ps = punches("E1", "2026-11-02", ("IN", "10:30"), ("MEAL_START", "14:00"),
                 ("MEAL_END", "14:30"), ("OUT", "19:00")) + clean_day(day="2026-11-03")
    assert run(ps, rules) == []


# --- overtime and pay ---

def test_daily_overtime_maths(rules):
    assert overtime_minutes([540, 480, 480], rules["L1"]) == 60


def test_weekly_overtime_maths(rules):
    # 7 days of 8 hours: no daily overtime, 56 regular hours -> 8 hours weekly overtime
    assert overtime_minutes([480] * 7, rules["L1"]) == 8 * 60


def test_daily_and_weekly_overtime_do_not_double_count(rules):
    # 6 days of 9 hours: 6h daily overtime, 48 regular hours -> no weekly overtime
    assert overtime_minutes([540] * 6, rules["L1"]) == 6 * 60


def test_unpaid_overtime(rules):
    ps = clean_day(end="15:30")  # 9 hours worked
    pay = {("E1", MON): PayRecord("E1", MON, 9.0, 0.0)}
    assert types(run(ps, rules, pay=pay)) == ["unpaid_overtime"]


def test_paid_overtime_is_fine(rules):
    ps = clean_day(end="15:30")
    pay = {("E1", MON): PayRecord("E1", MON, 8.0, 1.0)}
    assert run(ps, rules, pay=pay) == []


# --- weekly hour limit ---

def test_over_weekly_limit(rules):
    employees = {"E1": emp(limit=24)}
    ps = []
    for day in ("2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"):  # 4 x 8h = 32h
        ps += clean_day(day=day)
    assert types(run(ps, rules, employees)) == ["over_weekly_limit"]


def test_at_the_limit_is_fine(rules):
    employees = {"E1": emp(limit=24)}
    ps = []
    for day in ("2026-11-02", "2026-11-03", "2026-11-04"):  # 3 x 8h = 24h
        ps += clean_day(day=day)
    assert run(ps, rules, employees) == []

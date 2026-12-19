from shiftsense.rules import load_rules


def test_every_site_has_rules():
    rules = load_rules()
    assert set(rules) == {"L1", "L2", "L3"}


def test_rule_values_are_the_documented_round_numbers():
    r = load_rules()["L1"]
    assert r.daily_overtime_after_min == 8 * 60
    assert r.weekly_overtime_after_min == 48 * 60
    assert r.meal_required_if_worked_more_than_min == 5 * 60
    assert r.meal_min_minutes == 30
    assert r.meal_must_start_within_min == 5 * 60
    assert r.min_rest_min == 11 * 60

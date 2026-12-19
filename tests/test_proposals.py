"""The propose tools' logic: checked inputs, before and after from the rule engine, and only a pending row."""
import pytest

from shiftsense.approvals import ApprovalStore
from shiftsense.wfm_tools import PENDING_MESSAGE, ToolInputError, WfmData

REASON = "the rule engine flagged this day; fix it as below"


@pytest.fixture(scope="module")
def base():
    return WfmData(approvals=ApprovalStore(":memory:"))


@pytest.fixture
def wfm(base):
    base._approvals = ApprovalStore(":memory:")  # a clean queue for every test
    return base


def test_add_missing_out_punch_clears_the_error(wfm):
    # E002 on 2026-11-02: IN 06:03, meal, and no OUT. The shift is planned to end at 14:30.
    r = wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="OUT")
    assert r.status == "pending" and r.message == PENDING_MESSAGE and not r.already_pending
    assert r.before["complete"] is False and r.before["problems"] == ["IN at 06:03 has no OUT"]
    assert r.after["complete"] is True and r.after["worked_hours"] == 7.95
    assert r.checks["clears_error"] is True
    assert wfm.approvals.get(r.change_id).status == "pending"


def test_proposing_changes_no_data(wfm):
    n_punches = len(wfm.punches)
    wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="OUT")
    assert len(wfm.punches) == n_punches
    day = wfm.get_timesheet("E002", "2026-11-02").days[0]
    assert day.complete is False  # still missing until a manager approves


def test_same_proposal_twice_is_queued_once(wfm):
    a = wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="OUT")
    b = wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="OUT")
    assert b.change_id == a.change_id and b.already_pending
    assert len(wfm.approvals.list()) == 1


def test_a_fix_that_does_not_clear_the_error_says_so(wfm):
    r = wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="IN")
    assert r.checks["clears_error"] is False and r.after["complete"] is False


def test_pay_unpaid_overtime(wfm):
    # E009, week of 2026-11-02: overtime owed 2.00h but paid 0.00h.
    r = wfm.propose_correction("P00663", "unpaid_overtime", "pay_overtime", REASON, hours=2)
    assert r.before == {"regular_hours": 42.0, "overtime_hours": 0.0}
    assert r.after == {"regular_hours": 40.0, "overtime_hours": 2.0}
    assert r.checks["clears_error"] is True


def test_cannot_pay_more_overtime_than_is_owed(wfm):
    with pytest.raises(ToolInputError, match="too many"):
        wfm.propose_correction("P00663", "unpaid_overtime", "pay_overtime", REASON, hours=5)


def test_remove_second_site_punches_clears_an_overlap(wfm):
    # E004 on 2026-11-04 clocked in at L2 06:59-08:44 while still clocked in at L1.
    l2 = [p.punch_id for p in wfm.punches_by_day[("E004", wfm.periods[0].replace(day=4))] if p.location_id == "L2"]
    r = wfm.propose_correction(l2[0], "overlapping_punches", "remove_site_punches", REASON)
    assert r.change["punch_ids"] == l2 and r.change["location_id"] == "L2"
    assert r.before["overlaps"] == 1 and r.after["overlaps"] == 0 and r.after["complete"]
    assert r.checks["clears_error"] is True


def test_edit_punch_time(wfm):
    r = wfm.propose_correction("P00085", "missed_punch", "edit_punch_time", REASON, time="06:00")
    assert r.change == {"action": "edit_punch_time", "punch_id": "P00085", "from": "06:03", "to": "06:00"}


@pytest.mark.parametrize("kwargs, match", [
    (dict(punch_id="P99999", error_type="missed_punch", action="add_punch"), "unknown punch"),
    (dict(punch_id="P00085", error_type="missed_meal_break", action="add_punch"), "no data fix"),
    (dict(punch_id="P00085", error_type="short_rest", action="remove_punch"), "no data fix"),
    (dict(punch_id="P00085", error_type="missed_punch", action="approve"), "unknown action"),
    (dict(punch_id="P00085", error_type="missed_punch", action="add_punch", punch_type="OUT"), "time"),
    (dict(punch_id="P00085", error_type="missed_punch", action="add_punch", time="25:00", punch_type="OUT"), "time"),
    (dict(punch_id="P00085", error_type="missed_punch", action="add_punch", time="14:30"), "punch_type"),
    (dict(punch_id="P00085", error_type="missed_punch", action="pay_overtime", hours=1), "only for unpaid"),
    (dict(punch_id="P00085", error_type="missed_punch", action="add_punch", time="14:30", punch_type="OUT",
          reason="fix"), "reason"),
])
def test_bad_proposals_are_refused_and_nothing_is_queued(wfm, kwargs, match):
    kwargs.setdefault("reason", REASON)
    with pytest.raises(ToolInputError, match=match):
        wfm.propose_correction(**kwargs)
    assert wfm.approvals.list() == []


def test_swap_decision_compares_with_the_rule_engine(wfm):
    agree = wfm.propose_swap_decision("R003", "decline", "taker lacks the skill the shift needs")
    assert agree.checks == {"rule_engine_recommendation": "decline", "matches_rule_engine": True,
                            "failed_checks": ["skill"]}
    assert agree.after["status"] == "declined"
    disagree = wfm.propose_swap_decision("R003", "approve", "the requester asked politely")
    assert disagree.checks["matches_rule_engine"] is False
    assert disagree.after["assigned_to"] != disagree.before["assigned_to"]  # approve hands the shift over
    assert len(wfm.approvals.list("pending")) == 2


def test_swap_decision_rejects_bad_input(wfm):
    with pytest.raises(ToolInputError):
        wfm.propose_swap_decision("R003", "maybe", REASON)
    with pytest.raises(ToolInputError, match="unknown swap"):
        wfm.propose_swap_decision("R999", "approve", REASON)


def test_no_name_or_email_in_a_proposal(wfm):
    r = wfm.propose_correction("P00085", "missed_punch", "add_punch", REASON, time="14:30", punch_type="OUT")
    text = r.model_dump_json()
    emp = wfm.employees["E002"]
    assert emp.name not in text and "@" not in text

"""The approval queue: pending until a manager decides, decided once, and kept as an audit log."""
import pytest

from shiftsense.approvals import ApprovalError, ApprovalStore
from shiftsense.manager import main as manager_main


def _add(store, target="P00001", payload=None, **kw):
    return store.add(kind="punch_correction", target_id=target, employee_id="E001", error_type="missed_punch",
                     payload=payload or {"action": "add_punch", "time": "14:30"}, before={"complete": False},
                     after={"complete": True}, checks={"clears_error": True},
                     reason="IN has no OUT; add OUT at shift end", **kw)


def test_new_changes_start_pending_with_ids_in_order():
    store = ApprovalStore(":memory:")
    a, b = _add(store), _add(store, target="P00002")
    assert (a.change_id, b.change_id) == ("C0001", "C0002")
    assert a.status == "pending" and a.proposed_by == "agent" and a.decided_by is None
    assert [r.change_id for r in store.list("pending")] == ["C0001", "C0002"]


def test_manager_decision_is_recorded():
    store = ApprovalStore(":memory:")
    cid = _add(store).change_id
    rec = store.decide(cid, "approve", "M001", "checked with the supervisor")
    assert rec.status == "approved" and rec.decided_by == "M001" and rec.decided_at
    assert rec.decision_note == "checked with the supervisor"
    assert store.list("pending") == [] and len(store.list("approved")) == 1


def test_a_change_is_decided_only_once():
    store = ApprovalStore(":memory:")
    cid = _add(store).change_id
    store.decide(cid, "reject", "M001")
    with pytest.raises(ApprovalError, match="already rejected"):
        store.decide(cid, "approve", "M002")


@pytest.mark.parametrize("decision, manager", [("approve", ""), ("approve", "  "), ("maybe", "M001")])
def test_decision_needs_a_manager_and_a_valid_choice(decision, manager):
    store = ApprovalStore(":memory:")
    cid = _add(store).change_id
    with pytest.raises(ApprovalError):
        store.decide(cid, decision, manager)
    assert store.get(cid).status == "pending"


def test_unknown_change():
    with pytest.raises(ApprovalError, match="unknown change"):
        ApprovalStore(":memory:").get("C0042")


def test_find_pending_matches_the_same_change_only():
    store = ApprovalStore(":memory:")
    rec = _add(store)
    assert store.find_pending("punch_correction", "P00001", {"time": "14:30", "action": "add_punch"}).change_id \
        == rec.change_id
    assert store.find_pending("punch_correction", "P00001", {"action": "add_punch", "time": "14:45"}) is None
    store.decide(rec.change_id, "approve", "M001")
    assert store.find_pending("punch_correction", "P00001", rec.payload) is None


def test_queue_is_kept_in_a_file(tmp_path):
    path = tmp_path / "q.db"
    cid = _add(ApprovalStore(path)).change_id
    assert ApprovalStore(path).get(cid).status == "pending"


def test_manager_command_line(tmp_path, capsys):
    path = str(tmp_path / "q.db")
    store = ApprovalStore(path)
    _add(store)
    _add(store, target="P00002")
    assert manager_main(["--db", path, "list"]) == 0
    assert "2 change(s)" in capsys.readouterr().out
    assert manager_main(["--db", path, "show", "C0001"]) == 0
    assert '"before"' in capsys.readouterr().out
    assert manager_main(["--db", path, "approve", "C0001", "--manager", "M001"]) == 0
    assert manager_main(["--db", path, "reject", "C0002", "--manager", "M001", "--note", "wrong day"]) == 0
    assert manager_main(["--db", path, "approve", "C0001", "--manager", "M002"]) == 1  # already decided
    capsys.readouterr()
    assert manager_main(["--db", path, "list", "--status", "all"]) == 0
    out = capsys.readouterr().out
    assert "approved by M001" in out and "rejected by M001" in out

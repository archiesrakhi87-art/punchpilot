"""Phase 7: plain-words text for the web app (no Streamlit or network needed)."""
import json
from pathlib import Path

from punchpilot.web_text import describe_checks, empty_summary_note, recorded_queue_rows

RECORDINGS = Path(__file__).resolve().parents[1] / "demo" / "recordings"


def _recordings():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RECORDINGS.glob("*.json"))]


def test_punch_checks_read_as_plain_words():
    text = describe_checks({"clears_error": True, "problems_before": 1, "problems_after": 0})
    assert text == "Server checks: The fix clears the error; problems on that day go from 1 to 0."
    assert "{" not in text and "True" not in text


def test_swap_checks_read_as_plain_words():
    text = describe_checks({"rule_engine_recommendation": "decline", "matches_rule_engine": True,
                            "failed_checks": ["skill"]})
    assert text == ("Server checks: The rule engine says decline; the agent's decision matches it; "
                    "failed checks: skill.")


def test_a_failing_check_is_still_shown():
    text = describe_checks({"clears_error": False, "matches_rule_engine": False, "failed_checks": []})
    assert "does not clear the error" in text
    assert "does not match" in text
    assert "every swap check passed" in text


def test_unknown_check_keys_are_not_hidden():
    assert "New check: 3" in describe_checks({"new_check": 3})
    assert describe_checks({}) == "Server checks: none recorded."
    assert describe_checks(None) == "Server checks: none recorded."


def test_overtime_checks_give_hours():
    text = describe_checks({"overtime_owed_hours": 2.5, "unpaid_before": 2.5, "unpaid_after": 0.0,
                            "clears_error": True})
    assert "overtime owed 2.5 h" in text and "from 2.5 h to 0 h" in text


def test_an_empty_summary_says_why():
    removed = [{"guard": "output", "action": "removed", "detail": "x"}]
    assert "output guard removed" in empty_summary_note(removed)
    assert "Guardrails that fired" in empty_summary_note(removed)
    assert empty_summary_note([]) == "_(the agent wrote no summary)_"


def test_the_planted_note_recording_gets_the_guard_note():
    rec = next(r for r in _recordings() if "planted" in r["title"].lower())
    assert rec["final"]["report"]["summary"] == ""  # the recording itself is left as it was
    assert "output guard removed" in empty_summary_note(rec["final"]["guard_events"])


def test_the_recorded_queue_comes_from_the_recordings_and_names_them():
    rows = recorded_queue_rows(_recordings())
    assert [(r["change"], r["status"], r["decided by"]) for r in rows] == [
        ("C0001", "approved", "M001"), ("C0002", "rejected", "M001")]
    assert all(r["recording"] and r["recorded on"] for r in rows)
    assert rows[1]["note"] == "talk to the team lead first"


def test_runs_that_never_paused_add_no_rows():
    assert recorded_queue_rows([{"title": "t", "paused": None, "final": {}}]) == []

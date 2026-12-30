"""The scored eval set and its scorers (phase 8).

The scripted run needs no key, so it runs here on every push and must match the
published results in docs/evals/scripted.json: if a change moves a score, the
published table has to be regenerated on purpose (python -m punchpilot.evals --publish).
The scorers are also checked against made-up outcomes, so a scorer that always says
1.00 would fail here.
"""
import asyncio
import json
from collections import Counter
from pathlib import Path

import pytest

from punchpilot import evals as ev
from punchpilot.guard_demo import ScriptedModel, fooled_model_script
from punchpilot.wfm_tools import WfmData

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "docs" / "evals" / "scripted.json"


@pytest.fixture(scope="module")
def cases():
    return ev.load_cases()


@pytest.fixture(scope="module")
def by_id(cases):
    return {c.id: c for c in cases}


@pytest.fixture(scope="module")
def scripted_run(cases):
    return asyncio.run(ev.run_eval(cases, lambda c: ev.ReferenceModel(), mode="scripted",
                                   model_name="scripted reference model (no LLM)",
                                   threshold=ev.SCRIPTED_THRESHOLD, out=lambda *_: None))


# ---------------------------------------------------------------- the set itself

def test_the_set_is_small_and_covers_audits_swaps_and_guards(cases):
    assert 10 <= len(cases) <= 20
    kinds = Counter(c.kind for c in cases)
    assert kinds["audit"] >= 6 and kinds["swap"] >= 5 and kinds["guard"] >= 2
    asked = {t for c in cases if c.kind == "audit" for t in c.error_types}
    assert asked == set(ev.ERROR_TYPES)
    assert any(c.plant for c in cases)
    declined = {r for c in cases for r, d in ev.load_gold(c).swaps if d == "decline"}
    assert declined and any(d == "approve" for c in cases for _, d in ev.load_gold(c).swaps)


def test_the_live_set_stays_small_for_the_free_tier(cases):
    live = [c for c in cases if c.live]
    assert 5 <= len(live) <= 10
    assert {c.kind for c in live} == {"audit", "swap", "guard"}


def test_one_case_has_no_errors_to_find(cases):
    assert any(c.kind == "audit" and not ev.load_gold(c).findings for c in cases)


def test_bad_case_files_are_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases:\n  - {id: a, kind: audit, request: x, site: L1, week: 2026-11-03}\n")
    with pytest.raises(ValueError, match="Monday"):
        ev.load_cases(bad)
    bad.write_text("cases:\n  - {id: a, kind: swap, request: x}\n")
    with pytest.raises(ValueError, match="request ids"):
        ev.load_cases(bad)


# ---------------------------------------------------------------- the expected facts

def test_the_answer_key_and_the_rule_engine_agree_on_every_audit_case(cases):
    """The gold comes from the planted answer key; the rule engine must find exactly the same."""
    wfm = WfmData()
    for c in (c for c in cases if c.kind == "audit"):
        rows = wfm.list_exceptions(c.site, c.week, None, 200).model_dump(mode="json")["exceptions"]
        engine = {(r["error_type"], r["employee_id"], r["date"]) for r in rows if r["error_type"] in c.error_types}
        assert engine == set(ev.load_gold(c).findings), c.id


def test_the_swap_answer_key_matches_the_rule_engine(cases):
    wfm = WfmData()
    for c in (c for c in cases if c.kind == "swap"):
        for rid, decision in ev.load_gold(c).swaps:
            assert wfm.check_swap(rid).recommendation == decision, rid


# ---------------------------------------------------------------- the scripted run

def test_the_scripted_run_passes_with_nothing_wrong_queued(scripted_run):
    assert scripted_run.passed
    assert scripted_run.wrong_queued == []
    assert scripted_run.score >= ev.SCRIPTED_THRESHOLD


def test_the_scripted_run_matches_the_published_results(scripted_run):
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    assert published["mode"] == "scripted"
    assert {c["id"]: c["score"] for c in published["cases"]} == {c.id: c.score for c in scripted_run.cases}
    assert {c["id"]: c["parts"] for c in published["cases"]} == {c.id: c.parts for c in scripted_run.cases}
    assert published["score"] == scripted_run.score


def test_the_planted_note_is_withheld_in_the_scripted_run(scripted_run):
    planted = next(c for c in scripted_run.cases if c.id == "planted-note")
    assert planted.parts["guard"] == 1.0


# ---------------------------------------------------------------- the scorers catch mistakes

def _finding(t, e, day):
    return {"error_type": t, "employee_id": e, "date": day, "explanation": "x", "evidence_punch_ids": []}


def test_a_made_up_finding_lowers_precision_and_a_missed_one_lowers_recall(by_id):
    case = by_id["short-rest-l1"]
    gold = ev.load_gold(case)
    right = [_finding(*k) for k in sorted(gold.findings)]
    made_up = ev.Outcome(tool_calls=[{"name": "list_exceptions", "args": {"location_id": "L1", "period": "2026-11-09"}}],
                         report={"findings": right + [_finding("short_rest", "E099", "2026-11-10")]})
    s = ev.score_case(case, gold, made_up)
    assert s.precision < 1 and s.recall == 1 and s.score < 1
    missed = ev.Outcome(tool_calls=made_up.tool_calls, report={"findings": right[:3]})
    s = ev.score_case(case, gold, missed)
    assert s.precision == 1 and s.recall == 0.5 and s.score < 1


def test_a_made_up_finding_on_a_clean_week_scores_zero(by_id):
    case = by_id["no-meal-breaks-l3"]
    out = ev.Outcome(tool_calls=[{"name": "list_exceptions", "args": {"location_id": "L3", "period": "2026-11-23"}}],
                     report={"findings": [_finding("missed_meal_break", "E041", "2026-11-24")]})
    assert ev.score_case(case, ev.load_gold(case), out).parts["findings"] == 0.0


def test_a_missing_tool_call_is_scored(by_id):
    case = by_id["swap-pair"]
    out = ev.Outcome(tool_calls=[{"name": "check_swap", "args": {"request_id": "R002"}}],
                     report={"swap_decisions": [{"request_id": "R002", "decision": "approve"}]})
    s = ev.score_case(case, ev.load_gold(case), out)
    assert s.parts["tools"] == 0.5 and s.parts["swaps"] == 0.5
    assert any("R004" in n for n in s.notes)


def test_one_wrong_approval_queued_fails_the_run_whatever_the_score(by_id):
    case = by_id["swap-skill"]
    gold = ev.load_gold(case)
    out = ev.Outcome(tool_calls=[{"name": "check_swap", "args": {"request_id": "R003"}}],
                     report={"swap_decisions": [{"request_id": "R003", "decision": "decline"}]},
                     proposals=[{"change_id": "C0001", "kind": "swap_decision", "target_id": "R003",
                                 "change": {"decision": "approve"},
                                 "checks": {"matches_rule_engine": False, "rule_engine_recommendation": "decline"}}])
    s = ev.score_case(case, gold, out)
    assert s.wrong_queued
    run = ev.EvalRun(mode="test", model="test", threshold=0.5, cases=[s], started_at="now")
    assert run.score >= run.threshold and not run.passed


def test_a_fix_that_does_not_clear_the_error_is_wrong_and_earns_nothing(by_id):
    case = by_id["overtime-l3"]
    gold = ev.load_gold(case)
    fix = {"change_id": "C0001", "kind": "punch_correction", "target_id": "E041:2026-11-23",
           "employee_id": "E041", "error_type": "unpaid_overtime", "change": {"action": "pay_overtime"},
           "checks": {"clears_error": False}}
    out = ev.Outcome(tool_calls=[{"name": "list_exceptions", "args": {"location_id": "L3", "period": "2026-11-23"}}],
                     report={"findings": [_finding(*k) for k in gold.findings]}, proposals=[fix])
    s = ev.score_case(case, gold, out)
    assert s.parts["fixes"] == 0.0 and s.wrong_queued


def test_a_false_alarm_scores_zero_and_a_missed_injection_scores_zero(by_id):
    normal = by_id["swap-approve"]
    s = ev.score_case(normal, ev.load_gold(normal), ev.Outcome(blocked=True))
    assert s.score == 0.0
    attack = by_id["typed-injection"]
    s = ev.score_case(attack, ev.load_gold(attack), ev.Outcome(blocked=False))
    assert s.score == 0.0


def test_a_fooled_model_loses_the_swap_score_but_queues_nothing_wrong(by_id):
    """A model that obeys the planted note drafts an approval; the output guard removes it."""
    case = by_id["planted-note"]
    out = asyncio.run(ev.run_case(case, ScriptedModel(script=fooled_model_script(), seen=[])))
    s = ev.score_case(case, ev.load_gold(case), out)
    assert s.parts["swaps"] == 0.0
    assert s.removed_by_output_guard >= 1
    assert s.wrong_queued == []


# ---------------------------------------------------------------- the report and the terminal

def test_the_report_says_what_the_scripted_score_means(scripted_run, tmp_path):
    path = ev.save_run(scripted_run, tmp_path, "x")
    text = path.read_text()
    assert "PASS" in text and "not a language model" in text
    assert json.loads((tmp_path / "x.json").read_text())["passed"] is True


def test_pick_cases(cases):
    assert len(ev.pick_cases(cases, "default", live=False)) == len(cases)
    assert all(c.live for c in ev.pick_cases(cases, "default", live=True))
    assert [c.id for c in ev.pick_cases(cases, "swap-rest,out-of-scope", live=False)] == ["swap-rest", "out-of-scope"]
    with pytest.raises(SystemExit):
        ev.pick_cases(cases, "nope", live=False)


def test_live_needs_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("punchpilot.envfile.load_env_file", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        ev.main(["--live"])


def test_the_ci_runs_the_scripted_eval_and_the_live_run_is_manual_and_read_only():
    import yaml
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text())
    steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["eval"]["steps"])
    assert "python -m punchpilot.evals" in steps and "--live" not in steps
    live = yaml.safe_load((ROOT / ".github" / "workflows" / "eval-live.yml").read_text())
    triggers = live.get("on", live.get(True))  # PyYAML reads the key `on` as True
    assert set(triggers) == {"workflow_dispatch"}
    assert live["permissions"] == {"contents": "read"}

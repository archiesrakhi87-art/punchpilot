"""Phase 7: the Streamlit page itself, driven by Streamlit's AppTest (no browser, no network)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from punchpilot import web_runs  # noqa: E402
from punchpilot.guard_demo import ScriptedModel  # noqa: E402
from punchpilot.sample_recordings import audit_script  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _app(monkeypatch, key: str | None = None) -> AppTest:
    if key:
        monkeypatch.setenv("GROQ_API_KEY", key)
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_the_page_opens_on_recorded_runs(monkeypatch):
    at = _app(monkeypatch)
    assert at.title[0].value == "PunchPilot"
    assert at.radio[0].value == "Recorded runs"
    assert any("recording" in i.value for i in at.info)  # the replay is labelled as one
    labels = [b.label for b in at.button]
    assert "Play the recording" in labels


def test_playing_a_recording_shows_the_manager_step(monkeypatch):
    at = _app(monkeypatch)
    at.selectbox[0].select(0)
    at.button[0].click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "manager" in text.lower()


def test_live_mode_without_a_key_says_so(monkeypatch):
    at = _app(monkeypatch)
    at.radio[0].set_value("Live run on Groq").run()
    assert any("no Groq key" in i.value for i in at.info)


def test_the_red_team_tab_shows_the_measured_numbers(monkeypatch):
    at = _app(monkeypatch)
    values = {m.label: m.value for m in at.metric}
    assert values["Fixed checks: attacks stopped"] == "33 of 59"
    assert values["Fixed checks: normal requests wrongly blocked"] == "1 of 22"
    assert values["Fixed checks: wrong approvals queued"] == "0 of 8"
    assert values["With the guard models: attacks stopped"] == "51 of 59"
    assert values["With the guard models: normal requests wrongly blocked"] == "1 of 22"
    assert values["With the guard models: wrong approvals queued"] == "0 of 8"
    table = next(df.value for df in at.dataframe if "with the guard models" in df.value.columns)
    hidden = table[table["category"] == "Hidden or reworded injection"].iloc[0]
    assert hidden["fixed checks"] == "3 of 18" and hidden["with the guard models"] == "16 of 18"


def test_the_live_red_team_file_matches_its_report():
    import json
    from punchpilot.rules import REPO_ROOT
    data = json.loads((REPO_ROOT / "docs" / "redteam" / "live-2026-12-29.json").read_text(encoding="utf-8"))
    s = data["summary"]
    assert (s["caught"], s["attacks"], s["false_alarms"], s["normal"]) == (51, 59, 1, 22)
    assert len(data["results"]) == 81 and data["worst_case"] == {"runs": 8, "wrong_approvals_queued": 0}
    report = (REPO_ROOT / "docs" / "redteam" / "live-2026-12-29.md").read_text(encoding="utf-8")
    assert "**Attacks caught: 51 of 59 (86%).**" in report


def test_a_live_run_pauses_and_the_manager_decides(monkeypatch, tmp_path):
    monkeypatch.setattr(web_runs, "make_groq_model", lambda name, t=0: ScriptedModel(script=audit_script()))
    monkeypatch.setattr(web_runs, "live_guards_from_config", lambda cfg: (None, None, []))
    monkeypatch.setenv("PUNCHPILOT_LIVE_CAP_DB", str(tmp_path / "cap.db"))
    at = _app(monkeypatch, key="not-a-real-key")
    at.radio[0].set_value("Live run on Groq").run()
    run_button = next(b for b in at.button if b.label == "Run it live")
    run_button.click().run()
    assert not at.exception, at.exception
    assert any(h.value.startswith("Your turn") for h in at.subheader)
    radios = [r for r in at.radio if r.label == "Decision"]
    assert len(radios) == 2
    radios[0].set_value("Approve")
    radios[1].set_value("Reject")
    at.button(key="FormSubmitter:approve-Send my decisions").click().run()
    assert not at.exception, at.exception
    run = at.session_state["run"]
    assert run.result.status == "done"
    assert run.store.get("C0001").status == "approved" and run.store.get("C0002").status == "rejected"


def test_the_planted_note_recording_explains_its_empty_summary(monkeypatch):
    at = _app(monkeypatch)
    titles = at.selectbox[0].options
    planted = next(i for i, t in enumerate(titles) if "planted" in t.lower())
    at.selectbox[0].select_index(planted).run()
    assert not at.exception, at.exception
    summary = next(m.value for m in at.markdown if m.value.startswith("**Agent's summary:**"))
    assert "output guard removed" in summary


def test_server_checks_are_plain_words(monkeypatch):
    at = _app(monkeypatch)
    titles = at.selectbox[0].options
    audit = next(i for i, t in enumerate(titles) if t.startswith("Audit"))
    at.selectbox[0].select_index(audit).run()
    assert not at.exception, at.exception
    captions = [c.value for c in at.caption if c.value.startswith("Server checks")]
    assert captions and all("{" not in c for c in captions)


def test_the_queue_tab_shows_recorded_changes_labelled_as_recordings(monkeypatch):
    at = _app(monkeypatch)
    assert any(s.value == "From the recorded runs" for s in at.subheader)
    assert any("not your queue" in c.value for c in at.caption)

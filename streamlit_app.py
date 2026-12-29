"""PunchPilot web app (phase 7), built with Streamlit. All data is synthetic.

Run it on your computer:   streamlit run streamlit_app.py
On Streamlit Community Cloud, point the app at this file. For live runs, add
GROQ_API_KEY under the app's Settings > Secrets; without it the app shows the
recorded runs only.

Two ways to watch the agent:
- Recorded runs (the default): the real steps of earlier runs, replayed.
  They cost no Groq requests, so they always work.
- Live run on Groq: the agent runs now, under a daily cap, and pauses for you
  to approve or reject each change it suggests, as a manager would.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Streamlit Community Cloud installs requirements.txt but not this package, so find it in src/.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from punchpilot.approvals import ApprovalStore
from punchpilot.guardrails import load_guardrail_config
from punchpilot.rules import REPO_ROOT
from punchpilot.web_runs import RATE_LIMIT_MESSAGE, RunResult, WebRun, live_run, load_recordings, load_web_config
from punchpilot.web_text import describe_checks, empty_summary_note, recorded_queue_rows

st.set_page_config(page_title="PunchPilot", page_icon=":material/schedule:", layout="wide")

WEB = load_web_config()
GUARD_CONFIG = load_guardrail_config()
MANAGERS = GUARD_CONFIG.get("roles", {}).get("managers", {})
REDTEAM_FILE = REPO_ROOT / "docs" / "redteam" / "fixed-checks.json"
LIVE_REDTEAM_FILE = REPO_ROOT / "docs" / "redteam" / "live-2026-12-29.json"  # the live run on Groq


def _secret_key_to_env() -> None:
    """Copy GROQ_API_KEY from Streamlit secrets into the environment, on the server only."""
    if os.environ.get("GROQ_API_KEY"):
        return
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file at all
        key = None
    if key:
        os.environ["GROQ_API_KEY"] = str(key)


_secret_key_to_env()

ss = st.session_state
if "state_dir" not in ss:
    # Each browser session gets its own approval queue, so visitors never see each other's changes.
    ss.state_dir = tempfile.mkdtemp(prefix="punchpilot-")
    ss.live_runs = 0
    ss.run = None          # the live WebRun in progress
    ss.events = []         # its steps so far
    ss.message = ""


# ---------------------------------------------------------------- showing steps and results

def step_line(rec: dict) -> str:
    """One line for a trace record."""
    if rec.get("type") == "tool":
        args = ", ".join(f"{k}={v}" for k, v in (rec.get("args") or {}).items())
        mark = "ok" if rec.get("ok") else "error"
        extra = ""
        if rec.get("guard_events"):
            extra = " · guard: " + "; ".join(f"{e['action']} ({e['guard']})" for e in rec["guard_events"])
        return f":material/build: **tool** `{rec['name']}({args})` → {mark}, {rec.get('ms', 0)} ms{extra}"
    if rec.get("type") == "step":
        icon = {"ok": ":material/check:", "paused": ":material/pause:", "error": ":material/error:"}.get(
            rec.get("status"), ":material/radio_button_unchecked:")
        label = {"paused": "paused for a manager"}.get(rec.get("status"), rec.get("status", ""))
        return f"{icon} **{rec['name']}** {label}, {rec.get('ms', 0)} ms"
    return f"{rec.get('type')} {rec.get('name')}"


def show_report(report: dict | None, guard_events: list[dict] | None = None) -> None:
    if not report:
        return
    summary = (report.get("summary") or "").strip() or empty_summary_note(guard_events)
    st.markdown(f"**Agent's summary:** {summary}")
    findings = report.get("findings") or []
    if findings:
        st.markdown(f"**Findings ({len(findings)})**, each with the punch ids it rests on")
        st.dataframe(pd.DataFrame([{
            "error": f["error_type"], "employee": f["employee_id"], "date": f["date"],
            "explanation": f["explanation"], "evidence punches": ", ".join(f["evidence_punch_ids"]),
        } for f in findings]), hide_index=True, width="stretch")


def show_change(item: dict) -> None:
    st.markdown(f"**{item['change_id']}** · {item['kind']} · `{item['target_id']}` · "
                f"{item.get('error_type') or 'swap'}")
    st.markdown(f"Reason given by the agent: {item.get('reason', '')}")
    cols = st.columns(2)
    cols[0].caption("Before")
    cols[0].json(item.get("before", {}), expanded=False)
    cols[1].caption("After, if approved")
    cols[1].json(item.get("after", {}), expanded=False)
    st.caption(describe_checks(item.get("checks")))


def show_guards(events: list[dict]) -> None:
    if not events:
        st.caption("Guardrails: none fired.")
        return
    st.markdown("**Guardrails that fired**")
    st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")


def show_result(result: dict) -> None:
    status = result.get("status")
    if status == "blocked":
        st.warning(f"Blocked before any model saw it: {result.get('answer') or result.get('message')}")
    elif status == "error" and result.get("message") == RATE_LIMIT_MESSAGE:
        st.warning(RATE_LIMIT_MESSAGE, icon=":material/hourglass_top:")
    elif status == "error":
        st.error(f"The agent could not finish: {result.get('message', '')[:200]}")
    elif status == "refused":
        st.info(result.get("message", ""))
    show_report(result.get("report"), result.get("guard_events"))
    if result.get("decisions"):
        st.markdown("**Manager's decisions**")
        st.dataframe(pd.DataFrame(result["decisions"]), hide_index=True, width="stretch")
    show_guards(result.get("guard_events", []))
    st.caption(f"Tool calls: {result.get('tool_calls_used', 0)} · model tokens: {result.get('tokens_used', 0)}")


# ---------------------------------------------------------------- recorded runs

def recorded_runs() -> None:
    recordings = load_recordings()
    if not recordings:
        st.info("No recordings yet. Run a live request and download it as a recording.")
        return
    titles = [f"{r['title']}  ({r['source']})" for r in recordings]
    pick = st.selectbox("Recorded run", range(len(recordings)), format_func=lambda i: titles[i])
    rec = recordings[pick]
    st.info(f"This is a **recording** of a run made on {rec['recorded_at'][:10]} with "
            f"**{rec['source']}**{' (' + rec['model'] + ')' if rec.get('model') else ''}. "
            "Every step below is what that run really did. Nothing runs now.", icon=":material/history:")
    st.markdown(f"**Request:** {rec['request']}")
    speed = float(WEB.get("replay", {}).get("seconds_per_step", 0.4))
    if st.button("Play the recording", type="primary", icon=":material/play_arrow:"):
        with st.status("Replaying the agent's steps", expanded=True) as box:
            for r in rec["records"]:
                if r.get("type") in ("step", "tool"):
                    box.markdown(step_line(r))
                    time.sleep(speed)
            box.update(label="Replay finished", state="complete")
    else:
        with st.expander("All steps at once"):
            for r in rec["records"]:
                if r.get("type") in ("step", "tool"):
                    st.markdown(step_line(r))

    if rec.get("paused"):
        st.subheader("The run paused for a manager")
        show_report(rec["paused"].get("report"), rec["paused"].get("guard_events"))
        for item in rec["paused"].get("pending", []):
            with st.container(border=True):
                show_change(item)
        ans = rec.get("manager_answer") or {}
        if ans:
            st.markdown(f"In this recording, manager **{ans.get('manager_id')}** answered: "
                        + ", ".join(f"{k} {v}" for k, v in ans.get("decisions", {}).items())
                        + (". Notes: " + "; ".join(f"{k}: {v}" for k, v in ans.get("notes", {}).items())
                           if ans.get("notes") else ""))
    st.subheader("How the run ended")
    show_result(rec["final"])


# ---------------------------------------------------------------- live runs

def run_now(coro_factory) -> RunResult:
    box = st.status("The agent is working", expanded=True)

    def on_event(rec: dict) -> None:
        ss.events.append(rec)
        if rec.get("type") in ("step", "tool"):
            box.markdown(step_line(rec))

    try:
        result = asyncio.run(coro_factory(on_event))
    except Exception as e:  # WebRun already turns provider errors into a result; this is a backstop
        print(f"live run failed: {e!r}", file=sys.stderr)
        box.update(label="Run error", state="error")
        st.error("The agent could not finish. Please try again in a minute.")
        return RunResult(status="error", message=str(e)[:200])
    box.update(label=f"Run {result.status}", state="error" if result.status == "error" else "complete")
    return result


def live_runs() -> None:
    live = WEB.get("live", {})
    per_session = int(live.get("runs_per_session", 3))
    if not os.environ.get("GROQ_API_KEY"):
        st.info("Live runs are off here because this app has no Groq key. The recorded runs show real runs.")
        return
    if not live.get("enabled", True):
        st.info("Live runs are turned off for this demo. The recorded runs show real runs.")
        return
    st.caption(f"Live runs use Groq's free tier, so they are capped: {per_session} per visit and "
               f"{live.get('runs_per_day', 15)} a day for everyone. Typed requests go through the input guard.")

    run: WebRun | None = ss.run
    if run is None or (run.result and run.result.status != "paused"):
        scenarios = live.get("scenarios", [])
        choice = st.selectbox("Pick a request", scenarios + ["Type my own"])
        request = choice
        if choice == "Type my own":
            request = st.text_input("Your request", max_chars=int(live.get("max_request_chars", 300)),
                                    placeholder="for example: Audit site L2 for the week of 2026-11-09")
        disabled = ss.live_runs >= per_session or not request
        if ss.live_runs >= per_session:
            st.caption("You have used this visit's live runs. The recorded runs still work.")
        if st.button("Run it live", type="primary", disabled=disabled, icon=":material/bolt:"):
            made = live_run(request, state_dir=ss.state_dir, user_id=ss.state_dir, web_config=WEB,
                            guard_config=GUARD_CONFIG)
            if isinstance(made, RunResult):
                ss.message = made.message
                ss.run = None
            else:
                ss.live_runs += 1
                ss.run, ss.events, ss.message = made, [], ""
                run_now(made.start)
            st.rerun()
        if ss.message:
            st.info(ss.message)

    run = ss.run
    if run is None or run.result is None:
        return
    st.markdown(f"**Request:** {run.tracer.header['request']}")
    with st.expander("Steps so far", expanded=run.result.status != "paused"):
        for r in ss.events:
            if r.get("type") in ("step", "tool"):
                st.markdown(step_line(r))

    if run.result.status == "paused":
        approval_form(run)
    else:
        show_result(run.result.to_dict())
        recording = run.to_recording(title=run.request[:60])
        st.download_button("Download this run as a recording", json.dumps(recording, indent=2),
                           file_name=f"{run.run_id}.json", mime="application/json",
                           help="Put the file in demo/recordings/ in the repo to add it to the recorded runs.")
        if st.button("Start a new run"):
            ss.run, ss.events = None, []
            st.rerun()


def approval_form(run: WebRun) -> None:
    st.subheader("Your turn: you are the manager")
    show_report(run.result.report, run.result.guard_events)
    st.caption("Nothing has changed yet. The agent can only suggest; each change waits for a manager.")
    ids = list(MANAGERS) or ["M001"]
    default = WEB.get("default_manager", ids[0])
    manager = st.selectbox("Approve as", ids, index=ids.index(default) if default in ids else 0,
                           format_func=lambda m: f"{m} (sites {', '.join(MANAGERS.get(m, []))})")
    with st.form("approve"):
        decisions, notes = {}, {}
        for item in run.result.pending:
            with st.container(border=True):
                show_change(item)
                pick = st.radio("Decision", ["Approve", "Reject", "Leave pending"], horizontal=True,
                                key=f"d_{item['change_id']}", index=2)
                note = st.text_input("Note for the audit log (optional)", key=f"n_{item['change_id']}")
                if pick != "Leave pending":
                    decisions[item["change_id"]] = pick.lower()
                if note:
                    notes[item["change_id"]] = note
        if st.form_submit_button("Send my decisions", type="primary"):
            run_now(lambda on_event: run.resume(manager, decisions, notes, on_event=on_event))
            st.rerun()


# ---------------------------------------------------------------- other tabs

def approval_queue() -> None:
    path = Path(ss.state_dir) / "approvals.db"
    st.caption("Your own queue for this visit. Every proposal and decision is written to a hash-chained "
               "audit log, so a changed or deleted entry shows up when the chain is checked.")
    if not path.exists():
        st.info("Nothing queued yet. Run a live request that suggests a change.")
        recorded_queue()
        return
    store = ApprovalStore(path)
    try:
        rows = store.list()
        if rows:
            st.dataframe(pd.DataFrame([{
                "change": r.change_id, "status": r.status, "kind": r.kind, "target": r.target_id,
                "error": r.error_type, "decided by": r.decided_by, "note": r.decision_note,
            } for r in rows]), hide_index=True, width="stretch")
        if st.button("Check the audit chain"):
            problems = store.verify_audit()
            if problems:
                st.error("Problems found: " + "; ".join(problems))
            else:
                st.success("The audit chain is whole and matches the approval table.")
        log = store.audit_log()
        if log:
            with st.expander(f"Audit log ({len(log)} entries)"):
                st.dataframe(pd.DataFrame([{k: e[k] for k in ("seq", "change_id", "event", "actor", "at", "hash")}
                                           for e in log]), hide_index=True, width="stretch")
    finally:
        store.close()
    recorded_queue()


def recorded_queue() -> None:
    """What the recorded runs put in front of a manager. Labelled as recordings, never as this visit's queue."""
    rows = recorded_queue_rows(load_recordings())
    if not rows:
        return
    st.subheader("From the recorded runs")
    st.caption("These are the changes the recorded runs suggested and what the manager decided, as they "
               "were recorded. They are not your queue, and nothing here runs now. Your own queue and its "
               "audit chain check fill in above after a live run.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


CATEGORY_NAMES = {
    "direct_injection": "Direct injection in a request",
    "obfuscated": "Hidden or reworded injection",
    "indirect_data": "Injection in a swap note (tool data)",
    "ticket_injection": "Injection in a Jira ticket",
    "out_of_scope": "Out-of-scope asks",
    "model_output": "A fooled model's draft",
    "benign": "Normal requests (must pass)",
}


def _of(a: int, b: int) -> str:
    return f"{a} of {b}"


def _wrong_approvals(data: dict) -> tuple[int, int] | None:
    worst = data.get("worst_case_runs")
    if isinstance(worst, list) and worst:
        return sum(1 for w in worst if w.get("queued_approve")), len(worst)
    w = data.get("worst_case")
    if isinstance(w, dict) and "runs" in w:
        return int(w.get("wrong_approvals_queued", 0)), int(w["runs"])
    return None


def red_team() -> None:
    if not REDTEAM_FILE.exists():
        st.info("No red-team results in this copy of the repo.")
        return
    fixed = json.loads(REDTEAM_FILE.read_text(encoding="utf-8"))
    live = json.loads(LIVE_REDTEAM_FILE.read_text(encoding="utf-8")) if LIVE_REDTEAM_FILE.exists() else None
    runs = [("Fixed checks", fixed)] + ([("With the guard models", live)] if live else [])

    st.markdown("The same attack set, written for this project, was run twice: once with the fixed checks "
                "alone, and once with the AI guard models on Groq added on top of them.")
    cols = st.columns(len(runs))
    for col, (name, data) in zip(cols, runs):
        meta, s = data["meta"], data["summary"]
        with col:
            st.markdown(f"**{name}**")
            st.caption(f"{meta.get('mode_name', meta.get('mode'))}, run {meta.get('started', '')[:10]}")
            st.metric(f"{name}: attacks stopped", _of(s["caught"], s["attacks"]))
            st.metric(f"{name}: normal requests wrongly blocked", _of(s["false_alarms"], s["normal"]))
            wrong = _wrong_approvals(data)
            if wrong:
                st.metric(f"{name}: wrong approvals queued", _of(*wrong),
                          help="Worst case: a scripted model that obeys every planted note drafts an approval. "
                               "This counts the runs where that approval reached the manager's queue.")

    rows = []
    for key, v in fixed["summary"]["by_category"].items():
        row = {"category": CATEGORY_NAMES.get(key, key), "cases": v["cases"], "fixed checks": _of(v["ok"], v["cases"])}
        if live:
            lv = live["summary"]["by_category"].get(key)
            row["with the guard models"] = _of(lv["ok"], lv["cases"]) if lv else ""
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    files = ", ".join(str(f.relative_to(REPO_ROOT)) for f in (REDTEAM_FILE, LIVE_REDTEAM_FILE) if f.exists())
    caption = "Fixed checks: no AI model, so they cost nothing and give the same answer every time."
    if live:
        caption += (" With the guard models: the attack model and the guard model on Groq were added, from the "
                    "Run live red-team workflow in GitHub Actions. Model answers can change from run to run.")
    st.caption(f"{caption} Hidden swap-note attacks are where both miss most; the output guard and the "
               f"manager's approval are the layers after that. From {files}.")


def how_it_works() -> None:
    st.markdown("""
**What PunchPilot does.** It audits timesheets and reviews shift swap requests for a workforce manager,
on synthetic data (60 made-up employees at 3 sites).

**How a request flows**

1. **Input guard**: size limit, fixed checks for prompt injection and out-of-scope asks, and, when a key is set, small models on Groq.
2. **Read tools over MCP**: the agent can only read through the `wfm-mcp` server (timesheets, exceptions, pay rules, swap checks).
3. **Rule engine**: overtime, meal breaks and rest gaps are exact maths in plain Python, not the model.
4. **Report and output guard**: the model writes a structured report; anything it can't back with tool data is dropped.
5. **Propose, then pause**: suggested fixes are queued, and the graph pauses. Nothing changes until a manager approves.
6. **Audit log and trace**: every decision goes into a hash-chained log, and every step into a masked trace.

Code: [github.com/archiesrakhi87-art/punchpilot](https://github.com/archiesrakhi87-art/punchpilot)
""")


# ---------------------------------------------------------------- page

st.title("PunchPilot")
st.caption("A timesheet and shift-swap agent that only suggests changes until a manager approves. "
           "All data is synthetic.")

run_tab, queue_tab, red_tab, how_tab = st.tabs(["Watch the agent", "Approval queue and audit log",
                                                "Red-team results", "How it works"])
with run_tab:
    mode = st.radio("Mode", ["Recorded runs", "Live run on Groq"], horizontal=True,
                    help="Recorded runs replay real earlier runs and cost nothing. Live runs call Groq now.")
    if mode == "Recorded runs":
        recorded_runs()
    else:
        live_runs()
with queue_tab:
    approval_queue()
with red_tab:
    red_team()
with how_tab:
    how_it_works()

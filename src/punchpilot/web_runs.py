"""Runs for the web app (phase 7), kept free of Streamlit so they can be tested.

A web page can't hold an open MCP connection between clicks, so one run is
two steps, each with its own connection to the wfm-mcp server:

1. start():  the agent reads, drafts its report and pauses for the manager
             (or finishes, when it has nothing to change).
2. resume(): the manager's Approve / Reject answer goes back into the same
             paused graph (same checkpointer, same thread id), and it finishes.

Every step is recorded through the phase 6 Tracer, so the page can show the
steps live and a finished run can be saved as a recording. A recording is
the real output of one run, with a `source` that says which model made it.
The app replays recordings by default, because Groq's free tier allows only
about 100 requests a day for everyone together.

All data is synthetic.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from . import data as d
from .agent import _event, build_agent, live_guards_from_config, load_agent_config, make_groq_model
from .approvals import ApprovalStore
from .guardrails import Guardrails, load_guardrail_config
from .limits import UsageLimits
from .mcp_tools import McpToolbox
from .rules import REPO_ROOT
from .server import build_server
from .tracing import Tracer
from .wfm_tools import WfmData

WEB_CONFIG_PATH = REPO_ROOT / "config" / "web.yaml"
RECORDINGS_DIR = REPO_ROOT / "demo" / "recordings"
RECORDING_FORMAT = 1
CAP_DB_ENV_VAR = "PUNCHPILOT_LIVE_CAP_DB"  # where the daily live-run count is kept (all sessions share it)

OnEvent = Callable[[dict], None]
RATE_LIMIT_MESSAGE = "Groq's free limit was reached, try again in a minute."


def is_rate_limit(error: BaseException) -> bool:
    """True when Groq refused a request for its free limits (HTTP 413 or 429, rate_limit_exceeded).

    Looks through chained errors and through exception groups, since the MCP client's task
    group wraps an error raised inside the graph.
    """
    seen: set[int] = set()
    todo: list[BaseException] = [error]
    while todo:
        e = todo.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if getattr(e, "status_code", None) in (413, 429) or type(e).__name__ == "RateLimitError":
            return True
        if "rate_limit_exceeded" in str(e):
            return True
        inner = getattr(e, "exceptions", None)  # an exception group
        if isinstance(inner, (list, tuple)):
            todo.extend(x for x in inner if isinstance(x, BaseException))
        todo.extend(x for x in (e.__cause__, e.__context__) if x is not None)
    return False


def load_web_config(path: str | Path = WEB_CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------- the daily cap for live runs

class LiveRunCap:
    """Live runs allowed per day for every visitor together (UTC days).

    The agent's own UsageLimits still apply on top of this. This cap is lower,
    because each live run spends several of Groq's free requests.
    """

    def __init__(self, path: str | Path, per_day: int, clock: Callable[[], dt.datetime] | None = None):
        self.per_day = per_day
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS live_runs (at TEXT NOT NULL)")
        self._db.commit()

    def _day_start(self) -> str:
        now = self._clock()
        return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    def used_today(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM live_runs WHERE at >= ?", (self._day_start(),)).fetchone()[0]

    def left_today(self) -> int:
        return max(0, self.per_day - self.used_today())

    def take(self) -> bool:
        """Count one live run if any are left today. False when the cap is reached."""
        if self.used_today() >= self.per_day:
            return False
        with self._db:
            self._db.execute("INSERT INTO live_runs (at) VALUES (?)", (self._clock().isoformat(),))
        return True

    def close(self) -> None:
        self._db.close()


# ---------------------------------------------------------------- one run

@dataclass
class RunResult:
    """Where a run stands after start() or resume()."""
    status: str                       # "paused", "done", "blocked", "refused" or "error"
    report: dict | None = None
    pending: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    answer: str = ""
    guard_events: list[dict] = field(default_factory=list)
    tool_calls_used: int = 0
    tokens_used: int = 0
    message: str = ""                 # why a run was refused or failed

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class WebRun:
    """One request through the agent, in two steps that can be minutes apart.

    model: the chat model (Groq for live runs, a scripted model in tests and
           for the offline sample recordings).
    state_dir: where this visitor's approval queue lives. The app gives each
           browser session its own folder, so visitors never see each other's changes.
    """

    def __init__(self, request: str, *, model: BaseChatModel, state_dir: str | Path,
                 source: str, model_name: str = "", guard_model=None, attack_detector=None,
                 guard_config: dict | None = None, agent_config: dict | None = None,
                 data_dir: str | Path | None = None, read_only: bool = False,
                 first_events: list[dict] | None = None):
        self.request = request
        self.model = model
        self.source = source
        self.model_name = model_name
        self.state_dir = Path(state_dir)
        self.guard_config = guard_config or load_guardrail_config()
        self.agent_config = agent_config or load_agent_config()
        self.data_dir = Path(data_dir or d.DEFAULT_DATA_DIR)
        self.read_only = read_only
        self.first_events = list(first_events or [])
        self.run_id = uuid.uuid4().hex[:8]
        self.store = ApprovalStore(self.state_dir / "approvals.db")
        self.guardrails = Guardrails.standard(employees_csv=self.data_dir / "employees.csv",
                                              config=self.guard_config, guard_model=guard_model,
                                              attack_detector=attack_detector)
        self.tracer = Tracer(self.run_id, masker=self.guardrails.masker, request=request, metadata={
            "model": model_name, "source": source, "read_only": read_only})
        self.checkpointer = InMemorySaver()  # lives as long as this object, in the visitor's session
        self.cfg = {"configurable": {"thread_id": self.run_id},
                    "recursion_limit": self.agent_config.get("recursion_limit", 50)}
        self.manager_answer: dict | None = None
        self.result: RunResult | None = None
        self.paused_result: RunResult | None = None
        self._sent = 0  # tracer records already passed to on_event

    # ------------------------------------------------------------ graph plumbing

    async def _graph_run(self, payload: Any, on_event: OnEvent | None) -> RunResult:
        """Run the graph; a provider error ends the run with status "error" and a plain message."""
        try:
            return await self._graph_run_raw(payload, on_event)
        except Exception as e:  # the page shows a message instead of a stack trace
            traceback.print_exc(file=sys.stderr)  # still in the app's log
            self._flush(on_event)
            inner: BaseException = e
            while isinstance(getattr(inner, "exceptions", None), (list, tuple)) and inner.exceptions:
                inner = inner.exceptions[0]  # the real error inside the MCP client's exception group
            message = RATE_LIMIT_MESSAGE if is_rate_limit(e) else f"the agent hit an error: {str(inner)[:200]}"
            return RunResult(status="error", message=message)

    async def _graph_run_raw(self, payload: Any, on_event: OnEvent | None) -> RunResult:
        from mcp import Client
        wfm = WfmData(self.data_dir, approvals=self.store)
        role = "read_only" if self.read_only else "agent"
        server = build_server(wfm, role=role, locations=self.guardrails.roles.agent_sites)
        async with Client(server) as client:
            toolbox = await McpToolbox.load(client)
            graph = build_agent(self.model, toolbox, self.store,
                                max_tool_calls=self.agent_config.get("max_tool_calls", 8),
                                checkpointer=self.checkpointer, guardrails=self.guardrails,
                                read_only=self.read_only, tracer=self.tracer)
            async for _ in graph.astream(payload, self.cfg, stream_mode="updates"):
                self._flush(on_event)
            snap = await graph.aget_state(self.cfg)
        self._flush(on_event)
        return self._result_from(snap)

    def _flush(self, on_event: OnEvent | None) -> None:
        new = self.tracer.records[self._sent:]
        self._sent = len(self.tracer.records)
        if on_event is not None:
            for rec in new:
                on_event(rec)

    def _result_from(self, snap) -> RunResult:
        state = snap.values or {}
        pending: list[dict] = []
        for task in snap.tasks or ():
            for intr in getattr(task, "interrupts", ()) or ():
                value = getattr(intr, "value", None) or {}
                pending.extend(value.get("pending", []))
        if pending:
            status = "paused"
        elif state.get("blocked"):
            status = "blocked"
        elif state.get("error"):
            status = "error"
        else:
            status = "done"
        report = state.get("report")
        return RunResult(status=status, report=report, pending=pending,
                         decisions=list(state.get("decisions", []) or []),
                         answer=state.get("answer", "") or "",
                         guard_events=list(state.get("guard_events", []) or []),
                         tool_calls_used=state.get("tool_calls_used", 0) or 0,
                         tokens_used=state.get("tokens_used", 0) or 0,
                         message=str(state.get("error") or ""))

    # ------------------------------------------------------------ the two steps

    async def start(self, on_event: OnEvent | None = None) -> RunResult:
        payload = {"request": self.request, "run_id": self.run_id, "read_only": self.read_only,
                   "guard_events": self.first_events, "messages": [HumanMessage(self.request)]}
        self.result = await self._graph_run(payload, on_event)
        if self.result.status == "paused":
            self.paused_result = self.result
        else:
            self._finish_trace()
        return self.result

    async def resume(self, manager_id: str, decisions: dict[str, str], notes: dict[str, str] | None = None,
                     on_event: OnEvent | None = None) -> RunResult:
        if self.result is None or self.result.status != "paused":
            raise ValueError("this run is not waiting for a manager")
        self.manager_answer = {"manager_id": manager_id, "decisions": dict(decisions), "notes": dict(notes or {})}
        self.result = await self._graph_run(Command(resume=self.manager_answer), on_event)
        if self.result.status != "paused":
            self._finish_trace()
        return self.result

    def _finish_trace(self) -> None:
        r = self.result
        self.tracer.finish({"answer": r.answer, "blocked": r.status == "blocked", "error": r.message or None,
                            "tool_calls_used": r.tool_calls_used, "tokens_used": r.tokens_used,
                            "guard_events": r.guard_events, "decisions": r.decisions})

    # ------------------------------------------------------------ recordings

    def to_recording(self, title: str) -> dict:
        """Everything the page needs to replay this run, already masked by the Tracer."""
        if self.result is None or self.result.status == "paused":
            raise ValueError("finish the run (start, and resume if it paused) before saving it")
        return {
            "format": RECORDING_FORMAT,
            "title": title,
            "source": self.source,
            "model": self.model_name,
            "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "request": self.tracer.header["request"],
            "records": self.tracer.records,
            "paused": self.paused_result.to_dict() if self.paused_result else None,
            "manager_answer": self.manager_answer,
            "final": self.result.to_dict(),
        }


# ---------------------------------------------------------------- live runs from the page

def live_run(request: str, *, state_dir: str | Path, user_id: str, web_config: dict | None = None,
             guard_config: dict | None = None, agent_config: dict | None = None) -> WebRun | RunResult:
    """A WebRun on Groq, or a refused RunResult when a limit says no.

    Needs GROQ_API_KEY in the environment (on Streamlit Community Cloud, in the
    app's secrets). The key is read on the server and never sent to the page.
    """
    web_config = web_config or load_web_config()
    guard_config = guard_config or load_guardrail_config()
    agent_config = agent_config or load_agent_config()
    live = web_config.get("live", {})
    if not live.get("enabled", True):
        return RunResult(status="refused", message="Live runs are turned off for this demo.")
    if not os.environ.get("GROQ_API_KEY"):
        return RunResult(status="refused", message="Live runs need a Groq key, and none is set for this app.")
    state_dir = Path(state_dir)
    cap_path = web_config.get("cap_db") or os.environ.get(CAP_DB_ENV_VAR) or state_dir.parent / "live_runs.db"
    cap = LiveRunCap(Path(cap_path),
                     int(live.get("runs_per_day", 15)))
    try:
        if not cap.take():
            return RunResult(status="refused", message=(
                f"Today's {cap.per_day} live runs are used up (they reset at midnight UTC). "
                "The recorded runs still work."))
    finally:
        cap.close()
    limits = UsageLimits.from_config(guard_config, state_dir / "usage.db")
    admission = limits.admit(user_id)
    limits.close()
    if not admission.allowed:
        return RunResult(status="refused", message=admission.reason)
    first = [_event("limits", "read_only", admission.reason)] if admission.read_only else []
    guard_model, detector, off_events = live_guards_from_config(guard_config)
    model_name = agent_config["model"]
    return WebRun(request, model=make_groq_model(model_name, agent_config.get("temperature", 0)),
                  state_dir=state_dir, source="live run on Groq", model_name=model_name,
                  guard_model=guard_model, attack_detector=detector, guard_config=guard_config,
                  agent_config=agent_config, read_only=admission.read_only, first_events=first + off_events)


# ---------------------------------------------------------------- reading recordings

def load_recordings(directory: str | Path = RECORDINGS_DIR) -> list[dict]:
    """Every recording in the folder, live Groq runs first, then by title."""
    out = []
    for path in sorted(Path(directory).glob("*.json")):
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("format") != RECORDING_FORMAT:
            continue
        rec["_file"] = path.name
        out.append(rec)
    out.sort(key=lambda r: (not str(r.get("source", "")).startswith("live"), r.get("title", "")))
    return out


def save_recording(recording: dict, directory: str | Path = RECORDINGS_DIR, name: str | None = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = name or f"{recording['run_id']}.json"
    path = directory / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recording, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path

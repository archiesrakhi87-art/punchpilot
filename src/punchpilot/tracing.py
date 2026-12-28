"""Traces: what happened in one agent run, step by step (phase 6).

Every run of the agent can leave a trace you can open and show: the request (masked),
each step of the graph with its time, each tool call with its arguments and the
answer the model was shown, the model's draft, every guardrail that fired, what was
queued, what the manager decided, and the tokens used.

  Tracer        collects the steps while the graph runs (build_agent(..., tracer=...))
                and writes them as one JSON line per step to data/traces/<run id>.jsonl.
                Every string passes through the Masker first, so traces hold employee
                ids, never names, emails or phone numbers. Long text is cut short.
  show          python -m punchpilot.trace show <run id>   prints the trace as a timeline
  list          python -m punchpilot.trace list             lists saved traces
  langfuse      python -m punchpilot.trace langfuse <run id>
                sends a saved trace to Langfuse (optional: pip install langfuse, and set
                LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST). Only the
                masked trace file is sent, never the raw run.

Traces are local files and git ignores data/traces/. All data is synthetic.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import time
import datetime as dt
from pathlib import Path
from typing import Any, Callable

from .rules import REPO_ROOT

DEFAULT_TRACE_DIR = REPO_ROOT / "data" / "traces"
MAX_TEXT = 4000  # characters kept of any one string in a trace


def default_trace_dir() -> Path:
    return Path(os.environ.get("PUNCHPILOT_TRACE_DIR") or DEFAULT_TRACE_DIR)


def _message_view(m: Any) -> dict:
    kind = type(m).__name__
    view: dict[str, Any] = {"type": kind, "content": getattr(m, "content", "")}
    for attr in ("name", "status"):
        if getattr(m, attr, None):
            view[attr] = getattr(m, attr)
    calls = getattr(m, "tool_calls", None)
    if calls:
        view["tool_calls"] = [{"name": c["name"], "args": c.get("args", {})} for c in calls]
    usage = getattr(m, "usage_metadata", None)
    if usage:
        view["tokens"] = int(usage.get("total_tokens", 0) or 0)
    return view


def summarize_update(update: Any) -> Any:
    """What a graph step returned, in plain JSON (messages become small dicts)."""
    if not isinstance(update, dict):
        return update
    out: dict[str, Any] = {}
    for key, value in update.items():
        if key == "messages":
            out["messages"] = [_message_view(m) for m in value]
        elif key in ("tool_results",):
            continue  # the same data is in the tool messages; keep traces small
        else:
            out[key] = value
    return out


class Tracer:
    """Collects the steps of one run. Pass it to build_agent; call save() at the end."""

    def __init__(self, run_id: str, *, masker=None, request: str = "", metadata: dict | None = None,
                 max_text: int = MAX_TEXT, clock: Callable[[], float] = time.perf_counter):
        self.run_id = run_id
        self.masker = masker
        self.max_text = max_text
        self._clock = clock
        self._t0 = clock()
        self.records: list[dict] = []
        self.header = {"type": "run", "run_id": run_id,
                       "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                       "request": self._clean_request(request), "metadata": self._clean(metadata or {})}

    # ------------------------------------------------------------ cleaning

    def _text(self, text: str) -> str:
        if self.masker is not None:
            text = self.masker.mask_text(text)
        if len(text) > self.max_text:
            text = text[:self.max_text] + f"... [{len(text) - self.max_text} more characters]"
        return text

    def _clean_request(self, text: str) -> str:
        if self.masker is not None:
            text = self.masker.mask_request(text)
        return self._text(text)

    def _clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._text(value)
        if isinstance(value, dict):
            return {str(k): self._clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._clean(v) for v in value]
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        if isinstance(value, (dt.date, dt.datetime)):
            return value.isoformat()
        return self._text(str(value))

    # ------------------------------------------------------------ recording

    def elapsed_ms(self) -> int:
        return int((self._clock() - self._t0) * 1000)

    def record(self, kind: str, name: str, *, ms: int | None = None, **fields: Any) -> dict:
        rec = {"type": kind, "name": name, "seq": len(self.records) + 1, "at_ms": self.elapsed_ms()}
        if ms is not None:
            rec["ms"] = ms
        rec.update(self._clean(fields))
        self.records.append(rec)
        return rec

    def node(self, name: str, fn: Callable) -> Callable:
        """Wrap a graph step so its time and what it returned go in the trace."""
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapped(state):
                start = self._clock()
                try:
                    update = await fn(state)
                except BaseException as e:  # LangGraph's approval pause is raised as an exception
                    self.record("step", name, ms=int((self._clock() - start) * 1000),
                                status="paused" if "Interrupt" in type(e).__name__ else "error",
                                error=type(e).__name__)
                    raise
                self.record("step", name, ms=int((self._clock() - start) * 1000), status="ok",
                            output=summarize_update(update))
                return update
        else:
            @functools.wraps(fn)
            def wrapped(state):
                start = self._clock()
                try:
                    update = fn(state)
                except BaseException as e:
                    self.record("step", name, ms=int((self._clock() - start) * 1000),
                                status="paused" if "Interrupt" in type(e).__name__ else "error",
                                error=type(e).__name__)
                    raise
                self.record("step", name, ms=int((self._clock() - start) * 1000), status="ok",
                            output=summarize_update(update))
                return update
        return wrapped

    def finish(self, state: dict | None = None) -> None:
        """Add the end of the run: the answer, counts and every guardrail that fired."""
        state = state or {}
        self.record("end", "run", ms=self.elapsed_ms(), answer=state.get("answer", ""),
                    blocked=bool(state.get("blocked")), error=state.get("error"),
                    tool_calls_used=state.get("tool_calls_used", 0), tokens_used=state.get("tokens_used", 0),
                    guard_events=state.get("guard_events", []),
                    queued=[p.get("change_id") for p in state.get("proposals", []) or []],
                    decisions=state.get("decisions", []))

    def save(self, directory: str | Path | None = None) -> Path:
        directory = Path(directory) if directory else default_trace_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in [self.header, *self.records]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return path


# ---------------------------------------------------------------- reading traces

def load_trace(path_or_run: str | Path, directory: str | Path | None = None) -> list[dict]:
    path = Path(path_or_run)
    if not path.exists():
        path = (Path(directory) if directory else default_trace_dir()) / f"{path_or_run}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no trace {path_or_run!r} in {path.parent}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _short(value: Any, n: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 3] + "..."


def format_trace(records: list[dict]) -> str:
    """A trace as a timeline a person can read."""
    head, rest = records[0], records[1:]
    lines = [f"Run {head['run_id']}  started {head.get('started', '')}",
             f"Request: {head.get('request', '')}"]
    for r in rest:
        if r["type"] == "step":
            out = r.get("output") or {}
            bits = []
            for m in out.get("messages", []) if isinstance(out, dict) else []:
                if m.get("tool_calls"):
                    bits.append("asks for " + ", ".join(f"{c['name']}({_short(c['args'], 80)})"
                                                         for c in m["tool_calls"]))
                elif m["type"] == "ToolMessage":
                    bits.append(f"{m.get('name')} -> {_short(m.get('content', ''), 120)}")
                elif m.get("content"):
                    bits.append(_short(m["content"], 120))
            if isinstance(out, dict):
                for e in out.get("guard_events", []) or []:
                    bits.append(f"GUARD [{e['guard']}] {e['action']}: {_short(e['detail'], 140)}")
                if out.get("report"):
                    rep = out["report"]
                    bits.append(f"report: {len(rep.get('findings', []))} findings, "
                                f"{len(rep.get('corrections', []))} fixes, {len(rep.get('swap_decisions', []))} swaps")
                if out.get("proposals"):
                    bits.append("queued " + ", ".join(p.get("change_id", "?") for p in out["proposals"]))
                if out.get("decisions"):
                    bits.append("decided " + ", ".join(f"{d['change_id']} {d['status']}" for d in out["decisions"]))
            status = "" if r.get("status") == "ok" else f" [{r.get('status')}]"
            lines.append(f"+{r['at_ms']:>6} ms  {r['name']:<12}{r.get('ms', 0):>6} ms{status}  "
                         + ("; ".join(bits) if bits else ""))
        elif r["type"] == "tool":
            lines.append(f"+{r['at_ms']:>6} ms    tool {r['name']}({_short(r.get('args', {}), 80)}) "
                         f"{r.get('ms', 0)} ms {'ok' if r.get('ok') else 'error'}")
        elif r["type"] == "end":
            lines.append(f"End after {r.get('ms', 0)} ms: {r.get('tool_calls_used', 0)} tool calls, "
                         f"{r.get('tokens_used', 0)} tokens, {len(r.get('guard_events', []))} guardrail events, "
                         f"queued {r.get('queued') or 'nothing'}")
            if r.get("answer"):
                lines.append("Answer: " + _short(r["answer"], 300))
    return "\n".join(lines)


def list_traces(directory: str | Path | None = None) -> list[tuple[str, str, str]]:
    """(run id, started, request) for each saved trace, newest first."""
    directory = Path(directory) if directory else default_trace_dir()
    out = []
    for path in sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(path, encoding="utf-8") as f:
                head = json.loads(f.readline())
        except (ValueError, OSError):
            continue
        out.append((head.get("run_id", path.stem), head.get("started", ""), head.get("request", "")))
    return out


# ---------------------------------------------------------------- Langfuse (optional)

_AS_TYPE = {"guard_input": "guardrail", "guard_output": "guardrail", "plan": "generation",
            "draft": "generation", "tools": "tool", "approval": "span"}


def export_to_langfuse(records: list[dict], client=None) -> str:
    """Send a saved (already masked) trace to Langfuse. Returns the Langfuse trace id.

    client: a langfuse.Langfuse; by default one is made from the LANGFUSE_* environment
    variables. Step times are kept in each observation's metadata (ms, at_ms), because the
    observations are created at export time, not while the run happened.
    """
    if client is None:
        try:
            from langfuse import Langfuse
        except ImportError as e:
            raise SystemExit("Langfuse export needs the langfuse package: pip install langfuse") from e
        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            raise SystemExit("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY first (and LANGFUSE_HOST "
                             "if your project is not on the EU cloud).")
        client = Langfuse()
    head, rest = records[0], records[1:]
    end = next((r for r in rest if r["type"] == "end"), {})
    root = client.start_observation(name="punchpilot-run", as_type="agent", input=head.get("request"),
                                    metadata={"run_id": head["run_id"], "started": head.get("started"),
                                              **(head.get("metadata") or {})})
    for r in rest:
        if r["type"] == "end":
            continue
        meta = {"seq": r.get("seq"), "at_ms": r.get("at_ms"), "ms": r.get("ms"), "status": r.get("status")}
        as_type = "tool" if r["type"] == "tool" else _AS_TYPE.get(r["name"], "span")
        kwargs: dict[str, Any] = {"name": r["name"], "as_type": as_type, "metadata": meta}
        if r["type"] == "tool":
            kwargs.update(input=r.get("args"), output=r.get("shown"))
        else:
            out = r.get("output") if isinstance(r.get("output"), dict) else {}
            kwargs["output"] = r.get("output")
            tokens = sum(m.get("tokens", 0) for m in out.get("messages", []))
            if as_type == "generation" and tokens:
                kwargs["usage_details"] = {"total": tokens}
            if out.get("guard_events"):
                kwargs["level"] = "WARNING"  # a guardrail fired in this step
        root.start_observation(**kwargs).end()
    root.update(output=end.get("answer"), metadata={"run_id": head["run_id"], "ms": end.get("ms"),
                                                    "tokens_used": end.get("tokens_used"),
                                                    "tool_calls_used": end.get("tool_calls_used"),
                                                    "guard_events": end.get("guard_events"),
                                                    "queued": end.get("queued")})
    root.end()
    client.flush()
    return root.trace_id


# ---------------------------------------------------------------- terminal

def main(argv: list[str] | None = None) -> int:
    from .envfile import load_env_file
    load_env_file()
    ap = argparse.ArgumentParser(description="Read the traces PunchPilot saved for its agent runs.")
    ap.add_argument("--dir", default=None, help="trace folder (default $PUNCHPILOT_TRACE_DIR or data/traces)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list saved traces, newest first")
    show = sub.add_parser("show", help="print one trace as a timeline")
    show.add_argument("run", help="run id (printed at the end of each agent run) or a .jsonl path")
    show.add_argument("--json", action="store_true", help="print the raw JSON lines")
    lf = sub.add_parser("langfuse", help="send one saved trace to Langfuse")
    lf.add_argument("run")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        rows = list_traces(args.dir)
        if not rows:
            print(f"No traces yet in {Path(args.dir) if args.dir else default_trace_dir()}.")
        for run_id, started, request in rows:
            print(f"{run_id}  {started}  {_short(request, 80)}")
        return 0
    records = load_trace(args.run, args.dir)
    if args.cmd == "show":
        if args.json:
            for r in records:
                print(json.dumps(r, ensure_ascii=False))
        else:
            print(format_trace(records))
        return 0
    trace_id = export_to_langfuse(records)
    print(f"Sent run {records[0]['run_id']} to Langfuse as trace {trace_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

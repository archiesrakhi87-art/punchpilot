"""Open the PunchPilot agent in LangGraph Studio and watch it run, step by step.

    pip install -e ".[studio]"
    langgraph dev

`langgraph dev` reads langgraph.json in the repo root, which points here.
Studio then draws the graph and lights up each step as it runs:

    intake -> guard_input -> plan <-> tools -> draft -> guard_output -> propose -> approval -> finish

Click a step to see what it did: in `plan` the tool calls the model picked
(name and arguments), in `tools` what each tool returned, in `draft` the
report, and at `approval` the pause where you answer as the manager.

This is the same graph as the terminal run (agent.py build_agent), with the
same guardrails, built with server=True: Studio's local server brings its
own checkpointer, and the input is just {"request": "..."}. The wfm-mcp
server runs in the same process (no subprocess), on the synthetic data in
data/. Suggested changes go to the same approval queue as the terminal run
(data/approvals.db, or $PUNCHPILOT_APPROVALS_DB), so they also show in
`punchpilot-manager list`.

Model: Groq, as config/agent.yaml says, with GROQ_API_KEY from .env.
Set PUNCHPILOT_STUDIO_MODEL=scripted to use a scripted stand-in instead:
no key and no Groq tokens, a fixed audit of site L1 that suggests two
changes, and everything else real (MCP server, rule engine, guards, pause).
All data is synthetic.
"""
import asyncio
import contextlib
import functools
import os
from collections.abc import AsyncIterator
from typing import Any

try:
    from langgraph_sdk.runtime import ServerRuntime  # tells the server to pass its runtime to make_graph
except ImportError:  # an older langgraph-sdk; pip install -e ".[studio]" brings a new enough one
    ServerRuntime = Any

from . import data as d
from .agent import build_agent, live_guards_from_config, load_agent_config, make_groq_model
from .approvals import ApprovalStore, default_db_path
from .envfile import load_env_file
from .guardrails import Guardrails, load_guardrail_config
from .mcp_tools import McpToolbox
from .server import build_server
from .wfm_tools import WfmData

MODEL_ENV_VAR = "PUNCHPILOT_STUDIO_MODEL"
SAMPLE_REQUEST = "Audit site L1 for the week of 2026-11-02"


def studio_model_choice() -> str:
    """"groq" (the default) or "scripted"."""
    choice = (os.environ.get(MODEL_ENV_VAR) or "groq").strip().lower()
    if choice not in ("groq", "scripted"):
        raise ValueError(f"{MODEL_ENV_VAR} must be groq or scripted, not {choice!r}")
    return choice


def _scripted_model(for_run: bool):
    from .guard_demo import ScriptedModel
    from .sample_recordings import audit_script
    return ScriptedModel(script=audit_script() if for_run else [], seen=[])


def make_parts(for_run: bool) -> dict[str, Any]:
    """The model, guardrails and approval store for one Studio call.

    for_run is False when Studio only draws the graph or reads a thread: the
    graph's shape is the same, but no model is called, so no key is needed.
    """
    load_env_file()
    agent_config = load_agent_config()
    guard_config = load_guardrail_config()
    choice = studio_model_choice()
    guard_model = detector = None
    if not for_run:
        model = _scripted_model(False)  # never called; only the graph's shape is read
    elif choice == "scripted":
        model = _scripted_model(True)
    else:
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Put it in the .env file in the repo root, "
                               f"or set {MODEL_ENV_VAR}=scripted to run without a key.")
        model = make_groq_model(agent_config["model"], agent_config.get("temperature", 0))
        guard_model, detector, _ = live_guards_from_config(guard_config)
    guardrails = Guardrails.standard(config=guard_config, guard_model=guard_model, attack_detector=detector)
    store, wfm = shared_data(str(default_db_path()))
    return {"model": model, "guardrails": guardrails, "agent_config": agent_config, "store": store, "wfm": wfm}


@functools.lru_cache(maxsize=4)
def shared_data(approvals_path: str) -> tuple[ApprovalStore, WfmData]:
    """The approval queue and the loaded data, opened once and kept while `langgraph dev` runs."""
    store = ApprovalStore(approvals_path)
    return store, WfmData(d.DEFAULT_DATA_DIR, approvals=store)


@contextlib.asynccontextmanager
async def make_graph(runtime: ServerRuntime) -> AsyncIterator[Any]:
    """The graph factory that langgraph.json names. Studio calls it for each run and each read."""
    from mcp import Client
    # Reading .env, the config files and the CSVs is blocking file work: do it off the server's event loop.
    parts = await asyncio.to_thread(make_parts, runtime.execution_runtime is not None)
    store, guardrails = parts["store"], parts["guardrails"]
    server = build_server(parts["wfm"], role="agent", locations=guardrails.roles.agent_sites)
    async with Client(server) as client:
        toolbox = await McpToolbox.load(client)
        graph = build_agent(parts["model"], toolbox, store,
                            max_tool_calls=parts["agent_config"].get("max_tool_calls", 8),
                            guardrails=guardrails, server=True)
        yield graph.with_config(recursion_limit=parts["agent_config"].get("recursion_limit", 50))

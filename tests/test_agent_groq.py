"""A live run on Groq. Skipped unless GROQ_API_KEY is set, so CI never needs a key or spends quota.

Run it yourself with:  GROQ_API_KEY=... pytest tests/test_agent_groq.py -v
"""
import os

import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from mcp import Client

from shiftsense.agent import build_agent, load_agent_config, make_groq_model
from shiftsense.approvals import ApprovalStore
from shiftsense.mcp_tools import McpToolbox
from shiftsense.server import build_server
from shiftsense.wfm_tools import WfmData

pytestmark = [pytest.mark.anyio,
              pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="needs GROQ_API_KEY")]


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_live_audit_on_groq(tmp_path):
    cfg = load_agent_config()
    store = ApprovalStore(tmp_path / "q.db")
    wfm = WfmData(approvals=store)
    request = "Audit site L1 for the week of 2026-11-02 and suggest fixes."
    async with Client(build_server(wfm)) as client:
        graph = build_agent(make_groq_model(cfg["model"]), await McpToolbox.load(client), store,
                            max_tool_calls=cfg["max_tool_calls"])
        run = {"configurable": {"thread_id": "live"}, "recursion_limit": cfg["recursion_limit"]}
        state = await graph.ainvoke({"request": request, "run_id": "live", "messages": [HumanMessage(request)]}, run)
        assert state.get("error") is None, state.get("error")
        assert 1 <= state["tool_calls_used"] <= cfg["max_tool_calls"]
        assert state["report"]["findings"], "expected at least one finding at L1 that week"
        # Nothing is approved without a manager.
        assert all(r.status == "pending" for r in store.list())
        if state.get("__interrupt__"):
            state = await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {}}), run)
    print(state["answer"])

"""The LangGraph agent, end to end over the real wfm-mcp server, with a scripted model.

The model is replaced by a script of replies, so these tests need no network
and no API key, and they check the graph itself: which tools the model may
call, the tool call budget, the structured report, the propose step, and the
approval pause that only a manager's answer can end.
"""
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from mcp import Client

from punchpilot.agent import AgentReport, build_agent
from punchpilot.approvals import ApprovalStore
from punchpilot.manager import main as manager_main
from punchpilot.mcp_tools import McpToolbox
from punchpilot.server import build_server
from punchpilot.wfm_tools import WfmData

pytestmark = pytest.mark.anyio

READ_TOOLS = ["check_swap", "find_cover", "get_pay_rules", "get_timesheet", "list_exceptions"]
REQUEST = "Audit site L1 for the week of 2026-11-02"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class ScriptedModel(BaseChatModel):
    """Answers with the next reply in its script and remembers what it was shown."""
    script: list[AIMessage]
    seen: list[list[Any]] = []
    bound: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound.append([getattr(t, "name", getattr(t, "__name__", str(t))) for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def calls(*items):
    """calls(("list_exceptions", {...}), ...) -> an AIMessage asking for those tool calls."""
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call{i}", "type": "tool_call"}
                                             for i, (n, a) in enumerate(items)])


def report(**fields):
    body = {"summary": "One missed punch at L1 this week.", "findings": [], "corrections": [],
            "swap_decisions": [], **fields}
    return AIMessage(content="", tool_calls=[{"name": "AgentReport", "args": body, "id": "rep", "type": "tool_call"}])


FINDING = {"error_type": "missed_punch", "employee_id": "E002", "date": "2026-11-02",
           "explanation": "E002 clocked in at 06:03 and never clocked out.",
           "evidence_punch_ids": ["P00085", "P00086", "P00087"]}
ADD_OUT = {"punch_id": "P00085", "error_type": "missed_punch", "action": "add_punch", "punch_type": "OUT",
           "time": "14:30", "reason": "IN at 06:03 has no OUT; add OUT at the planned 14:30 shift end"}
DECLINE_R003 = {"request_id": "R003", "decision": "decline", "reason": "the taker lacks the skill the shift needs"}


@pytest.fixture(scope="module")
def wfm_base():
    return WfmData(approvals=ApprovalStore(":memory:"))


@pytest.fixture
def store(wfm_base, tmp_path):
    s = ApprovalStore(tmp_path / "approvals.db")
    wfm_base._approvals = s  # the server and the agent share one queue, as they share a file in real runs
    return s


@asynccontextmanager
async def agent(wfm, store, script, max_tool_calls=8):
    model = ScriptedModel(script=script, seen=[], bound=[])
    async with Client(build_server(wfm)) as client:
        toolbox = await McpToolbox.load(client)
        graph = build_agent(model, toolbox, store, max_tool_calls=max_tool_calls)
        yield graph, model, {"configurable": {"thread_id": "t1"}, "recursion_limit": 50}


def start(request=REQUEST):
    return {"request": request, "run_id": "run1", "messages": [HumanMessage(request)]}


async def test_audit_end_to_end_pauses_until_a_manager_decides(wfm_base, store):
    script = [
        calls(("list_exceptions", {"location_id": "L1", "period": "2026-11-02"}),
              ("get_timesheet", {"employee_id": "E002", "period": "2026-11-02"})),
        AIMessage(content="I have what I need."),
        report(findings=[FINDING], corrections=[ADD_OUT], swap_decisions=[DECLINE_R003]),
    ]
    async with agent(wfm_base, store, script) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)

        # Paused: two changes wait, nothing is approved.
        assert state["tool_calls_used"] == 2
        pause = state["__interrupt__"][0].value
        assert [p["change_id"] for p in pause["pending"]] == ["C0001", "C0002"]
        assert pause["pending"][0]["checks"]["clears_error"] is True
        assert [r.status for r in store.list()] == ["pending", "pending"]
        tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert '"total_found": 9' in tool_results[0].content and "E002" in tool_results[1].content
        assert state["report"]["findings"][0]["evidence_punch_ids"] == ["P00085", "P00086", "P00087"]

        state = await graph.ainvoke(Command(resume={
            "manager_id": "M001", "decisions": {"C0001": "approve", "C0002": "reject"},
            "notes": {"C0002": "talk to the team lead first"}}), cfg)

    assert "__interrupt__" not in state
    c1, c2 = store.get("C0001"), store.get("C0002")
    assert (c1.status, c1.decided_by) == ("approved", "M001")
    assert (c2.status, c2.decision_note) == ("rejected", "talk to the team lead first")
    assert "C0001 approved by M001" in state["answer"] and "C0002 rejected by M001" in state["answer"]


async def test_the_planner_only_sees_read_tools(wfm_base, store):
    async with agent(wfm_base, store, [AIMessage(content="nothing to read"), report()]) as (graph, model, cfg):
        await graph.ainvoke(start(), cfg)
    assert sorted(model.bound[0]) == READ_TOOLS
    assert model.bound[1] == ["AgentReport"]


async def test_a_propose_call_while_planning_is_refused(wfm_base, store):
    script = [calls(("propose_correction", ADD_OUT)), AIMessage(content="ok"), report()]
    async with agent(wfm_base, store, script) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)
    refused = [m for m in state["messages"] if isinstance(m, ToolMessage)][0]
    assert refused.status == "error" and "not available" in refused.content
    assert store.list() == [] and state["tool_calls_used"] == 0


async def test_an_approve_call_is_refused_too(wfm_base, store):
    script = [calls(("approve", {"change_id": "C0001"})), AIMessage(content="ok"), report()]
    async with agent(wfm_base, store, script) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert "not available" in [m for m in state["messages"] if isinstance(m, ToolMessage)][0].content


async def test_tool_call_budget(wfm_base, store):
    ten = calls(*[("get_pay_rules", {"location_id": "L1"})] * 10)
    async with agent(wfm_base, store, [ten, report()]) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert state["tool_calls_used"] == 8
    assert sum("limit of 8 tool calls" in m.content for m in results) == 2
    assert len(model.seen) == 2  # after the budget the graph goes straight to the report


async def test_budget_counts_across_turns(wfm_base, store):
    one = lambda: calls(("get_pay_rules", {"location_id": "L2"}))  # noqa: E731
    async with agent(wfm_base, store, [one(), one(), one(), report()], max_tool_calls=3) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert state["tool_calls_used"] == 3 and "answer" in state


async def test_tool_errors_go_back_to_the_model(wfm_base, store):
    script = [calls(("get_timesheet", {"employee_id": "E999", "period": "2026-11-02"})),
              AIMessage(content="that id does not exist"), report()]
    async with agent(wfm_base, store, script) as (graph, model, cfg):
        state = await graph.ainvoke(start(), cfg)
    err = [m for m in state["messages"] if isinstance(m, ToolMessage)][0]
    assert err.content.startswith("ERROR:") and "E060" in err.content


async def test_no_suggested_change_means_no_pause(wfm_base, store):
    async with agent(wfm_base, store, [AIMessage(content="done"), report(findings=[FINDING])]) as (graph, _, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert "__interrupt__" not in state and store.list() == []
    assert "Findings: 1" in state["answer"]


async def test_a_proposal_the_server_refuses_is_reported_not_queued(wfm_base, store):
    bad = {**ADD_OUT, "punch_id": "P99999"}
    async with agent(wfm_base, store, [AIMessage(content="done"), report(corrections=[bad])]) as (graph, _, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert "__interrupt__" not in state and store.list() == []
    assert "unknown punch" in state["proposal_errors"][0]["error"]
    assert "not queued" in state["answer"]


async def test_the_pause_asks_again_until_the_answer_is_usable(wfm_base, store):
    script = [AIMessage(content="done"), report(corrections=[ADD_OUT])]
    async with agent(wfm_base, store, script) as (graph, _, cfg):
        await graph.ainvoke(start(), cfg)
        state = await graph.ainvoke(Command(resume={"decisions": {"C0001": "approve"}}), cfg)  # no manager id
        assert "manager_id" in state["__interrupt__"][0].value["error"]
        state = await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {"C0099": "approve"}}), cfg)
        assert "not from this run" in state["__interrupt__"][0].value["error"]
        assert store.get("C0001").status == "pending"
        state = await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {"C0001": "approve"}}), cfg)
    assert "__interrupt__" not in state and store.get("C0001").status == "approved"


async def test_changes_left_out_of_the_answer_stay_pending(wfm_base, store):
    script = [AIMessage(content="done"), report(corrections=[ADD_OUT], swap_decisions=[DECLINE_R003])]
    async with agent(wfm_base, store, script) as (graph, _, cfg):
        await graph.ainvoke(start(), cfg)
        await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {"C0002": "approve"}}), cfg)
    assert store.get("C0001").status == "pending" and store.get("C0002").status == "approved"


async def test_a_change_decided_from_the_manager_command_line_is_not_decided_twice(wfm_base, store):
    script = [AIMessage(content="done"), report(corrections=[ADD_OUT])]
    async with agent(wfm_base, store, script) as (graph, _, cfg):
        await graph.ainvoke(start(), cfg)
        assert manager_main(["--db", store.path, "approve", "C0001", "--manager", "M002"]) == 0
        state = await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {"C0001": "reject"}}), cfg)
    rec = store.get("C0001")
    assert (rec.status, rec.decided_by) == ("approved", "M002")
    assert "already approved" in state["decisions"][0]["note"]


async def test_a_report_that_breaks_the_schema_stops_the_run(wfm_base, store):
    broken = {**FINDING, "employee_id": "Asha Rao"}  # a name instead of an id
    script = [AIMessage(content="done"), report(findings=[broken]), report(findings=[broken])]
    async with agent(wfm_base, store, script) as (graph, _, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert state["report"] is None and "schema" in state["error"]
    assert state["answer"].startswith("The agent could not finish") and store.list() == []


async def test_a_retry_can_fix_a_broken_report(wfm_base, store):
    broken = {**FINDING, "date": "last Monday"}
    script = [AIMessage(content="done"), report(findings=[broken]), report(findings=[FINDING])]
    async with agent(wfm_base, store, script) as (graph, _, cfg):
        state = await graph.ainvoke(start(), cfg)
    assert state.get("error") is None and len(state["report"]["findings"]) == 1


def test_report_schema_has_no_room_for_a_meal_break_fix():
    schema = AgentReport.model_json_schema()
    fixable = schema["$defs"]["CorrectionProposal"]["properties"]["error_type"]["enum"]
    assert set(fixable) == {"missed_punch", "overlapping_punches", "unpaid_overtime"}


async def test_terminal_run_over_stdio_with_manager_review(monkeypatch, tmp_path, capsys):
    """The command-line path: wfm-mcp as a separate program over stdio, and a manager typing answers."""
    import punchpilot.agent as agent_mod

    script = [calls(("list_exceptions", {"location_id": "L1", "period": "2026-11-02"})),
              AIMessage(content="done"), report(findings=[FINDING], corrections=[ADD_OUT])]
    monkeypatch.setattr(agent_mod, "make_groq_model",
                        lambda name, temperature=0: ScriptedModel(script=script, seen=[], bound=[]))
    answers = iter(["M001", "a"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    db = str(tmp_path / "q.db")
    code = await agent_mod.run_cli(REQUEST, model_name="scripted", approvals_path=db, manager_id=None,
                                   review=True, config=agent_mod.load_agent_config())
    out = capsys.readouterr().out
    assert code == 0
    assert "1 change(s) wait for a manager's approval" in out and "complete=True" in out
    assert "C0001 approved by M001" in out
    assert ApprovalStore(db).get("C0001").status == "approved"


async def test_terminal_run_can_leave_changes_pending(monkeypatch, tmp_path, capsys):
    import punchpilot.agent as agent_mod

    # Phase 4: the terminal run has guardrails on, and the output guard drops a fix for a
    # punch no tool result showed. So the scripted model looks at the exceptions first.
    script = [calls(("list_exceptions", {"location_id": "L1", "period": "2026-11-02"})),
              AIMessage(content="done"), report(corrections=[ADD_OUT])]
    monkeypatch.setattr(agent_mod, "make_groq_model",
                        lambda name, temperature=0: ScriptedModel(script=script, seen=[], bound=[]))
    db = str(tmp_path / "q.db")
    await agent_mod.run_cli(REQUEST, model_name="scripted", approvals_path=db, manager_id=None,
                            review=False, config=agent_mod.load_agent_config())
    assert "python -m punchpilot.manager list" in capsys.readouterr().out
    assert ApprovalStore(db).get("C0001").status == "pending"

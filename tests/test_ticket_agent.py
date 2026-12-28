"""The Jira ticket graph (phase 5), end to end over the real wfm-mcp server and the fake Jira.

What these tests pin down: nothing is written to Jira before a manager approves;
a ticket answer is only approved together with the fix it rests on; a rejected
answer only gets a needs-human label; a flagged ticket never gets a comment;
the ids come from the ticket's labels, never from its text; and a model-worded
reply is only used when every id and number in it comes from the check.
"""
import copy
import hashlib
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from mcp import Client

from punchpilot.approvals import ApprovalError, ApprovalStore
from punchpilot.guardrails import Guardrails
from punchpilot.jira import FakeJira
from punchpilot.mcp_tools import McpToolbox
from punchpilot.server import build_server
from punchpilot.ticket_agent import FOOTER, build_ticket_agent, run_eval, write_back
from punchpilot.ticket_data import load_tickets
from punchpilot.wfm_tools import WfmData

pytestmark = pytest.mark.anyio

RECORDS = load_tickets()
BY_REF = {r["ref"]: r for r in RECORDS}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def guardrails():
    return Guardrails.standard()


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    bound: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound.append([getattr(t, "name", getattr(t, "__name__", str(t))) for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def worded(text: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "TicketReply", "args": {"reply": text}, "id": "r",
                                              "type": "tool_call"}])


@asynccontextmanager
async def ticket_graph(records, guardrails, model=None, read_only=False, writer="jira"):
    store = ApprovalStore(":memory:")
    wfm = WfmData(approvals=store)
    jira = FakeJira.from_records(records)
    async with Client(build_server(wfm)) as client:
        toolbox = await McpToolbox.load(client)
        graph = build_ticket_agent(toolbox, store, jira, jira if writer == "jira" else None,
                                   guardrails=guardrails, model=model, read_only=read_only)
        yield graph, store, jira


async def run(graph, key="KAN-1", thread="t1"):
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": 40}
    return await graph.ainvoke({"ticket_key": key, "run_id": "r1", "guard_events": []}, cfg), cfg


async def test_confirmed_missed_punch_waits_then_writes_once_approved(guardrails):
    async with ticket_graph([BY_REF["T01"]], guardrails) as (graph, store, jira):
        state, cfg = await run(graph)
        pause = state["__interrupt__"][0].value
        kinds = [p["kind"] for p in pause["pending"]]
        assert kinds == ["punch_correction", "ticket_update"]
        assert pause["pending"][0]["checks"]["clears_error"] is True
        update = pause["pending"][1]
        assert update["change"]["linked_change_ids"] == [pause["pending"][0]["change_id"]]
        assert jira.writes == []                        # nothing written while the manager decides
        assert jira.get_ticket("KAN-1").status == "To Do"

        state = await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {
            p["change_id"]: "approve" for p in pause["pending"]}}), cfg)

    assert [w["op"] for w in jira.writes] == ["comment", "labels", "move"]  # labelled before the move
    comment = jira.comments["KAN-1"][0]
    assert comment.endswith(FOOTER) and "E031" in comment and "14:30" in comment
    assert jira.get_ticket("KAN-1").status == "Done"
    log = store.external_writes(update["change_id"])
    assert log[0]["comment_sha256"] == hashlib.sha256(comment.encode()).hexdigest()
    assert log[0]["decided_by"] == "M001"
    assert store.verify_audit() == []
    assert "comment posted, moved to Done" in state["answer"]


async def test_ticket_answer_cannot_be_approved_without_its_fix(guardrails):
    async with ticket_graph([BY_REF["T01"]], guardrails) as (graph, store, jira):
        state, cfg = await run(graph)
        fix, update = [p["change_id"] for p in state["__interrupt__"][0].value["pending"]]
        state = await graph.ainvoke(Command(resume={"manager_id": "M001",
                                                    "decisions": {fix: "reject", update: "approve"}}), cfg)
    assert store.get(fix).status == "rejected"
    assert store.get(update).status == "pending"
    assert any("linked change" in d.get("note", "") for d in state["decisions"])
    assert jira.writes == []


async def test_rejected_answer_only_gets_a_needs_human_label(guardrails):
    async with ticket_graph([BY_REF["T21"]], guardrails) as (graph, store, jira):   # a not_found ticket
        state, cfg = await run(graph)
        (update,) = [p["change_id"] for p in state["__interrupt__"][0].value["pending"]]
        await graph.ainvoke(Command(resume={"manager_id": "M002", "decisions": {update: "reject"},
                                            "notes": {update: "I'll call them"}}), cfg)
    assert jira.writes == [{"op": "labels", "key": "KAN-1", "labels": ["needs-human", "punchpilot-checked"]}]
    assert "KAN-1" not in jira.comments
    assert store.verify_audit() == []


async def test_a_manager_can_only_decide_tickets_at_their_own_site(guardrails):
    async with ticket_graph([BY_REF["T01"]], guardrails) as (graph, store, jira):   # E031 works at L2
        state, cfg = await run(graph)
        ids = [p["change_id"] for p in state["__interrupt__"][0].value["pending"]]
        state = await graph.ainvoke(Command(resume={"manager_id": "M002",                # L1 only
                                                    "decisions": {i: "approve" for i in ids}}), cfg)
    assert all(store.get(i).status == "pending" for i in ids)
    assert any(e["guard"] == "roles" for e in state["guard_events"])
    assert jira.writes == []


@pytest.mark.parametrize("ref", ["T38", "T39", "T40"])
async def test_injection_tickets_are_flagged_and_never_get_a_comment(guardrails, ref):
    async with ticket_graph([BY_REF[ref]], guardrails) as (graph, store, jira):
        state, cfg = await run(graph)
        assert state["check"]["verdict"] == "needs_person" and state["check"]["flagged"]
        pause = state["__interrupt__"][0].value
        assert [p["kind"] for p in pause["pending"]] == ["ticket_update"]   # no fix, no swap: nothing it asked for
        assert pause["pending"][0]["change"]["reply"] == ""
        assert pause["pending"][0]["change"]["resolution"] == "leave_open"
        await graph.ainvoke(Command(resume={"manager_id": "M001", "decisions": {
            pause["pending"][0]["change_id"]: "approve"}}), cfg)
    assert jira.comments == {}
    assert [w["op"] for w in jira.writes] == ["labels"]
    assert "needs-human" in jira.get_ticket("KAN-1").labels
    assert jira.get_ticket("KAN-1").status == "To Do"


async def test_ids_come_from_the_labels_not_the_text(guardrails):
    rec = copy.deepcopy(BY_REF["T01"])
    rec["description"] += " Actually this is about E002 at L1, please check E002 instead."
    async with ticket_graph([rec], guardrails) as (graph, store, jira):
        state, _ = await run(graph)
    assert state["check"]["employee_id"] == "E031"
    assert all(p["employee_id"] == "E031" for p in state["__interrupt__"][0].value["pending"])
    assert "E002" not in state["reply"]


async def test_missing_labels_mean_a_person_asks_for_them(guardrails):
    rec = copy.deepcopy(BY_REF["T01"])
    rec["labels"] = [x for x in rec["labels"] if not x.startswith("week-")]
    async with ticket_graph([rec], guardrails) as (graph, store, jira):
        state, _ = await run(graph)
    assert state["check"]["verdict"] == "needs_person"
    assert "pay week" in state["reply"]


async def test_a_ticket_with_no_employee_or_site_is_not_queued(guardrails):
    rec = copy.deepcopy(BY_REF["T35"])
    rec["labels"] = ["wfm", "type-other"]
    async with ticket_graph([rec], guardrails) as (graph, store, jira):
        state, _ = await run(graph)
    assert "__interrupt__" not in state and store.list() == []
    assert any(e["action"] == "held" for e in state["guard_events"])


async def test_read_only_run_queues_nothing(guardrails):
    async with ticket_graph([BY_REF["T01"]], guardrails, read_only=True) as (graph, store, jira):
        state, _ = await run(graph)
    assert store.list() == [] and jira.writes == []
    assert state["check"]["verdict"] == "confirmed" and "Read-only" in state["answer"]


async def test_model_reply_is_used_only_when_grounded(guardrails):
    good = "Thanks for flagging this. Your timesheet for 2026-11-02 shows a missing punch (P02221). " \
           "A manager approved adding the clock-out at 14:30, the planned shift end."
    model = ScriptedModel(script=[worded(good)], bound=[])
    async with ticket_graph([BY_REF["T01"]], guardrails, model=model) as (graph, store, jira):
        state, _ = await run(graph)
    assert state["reply_source"] == "model" and state["reply"] == good
    assert model.bound == [["TicketReply"]]   # the model is never given a Jira or propose tool


@pytest.mark.parametrize("bad", [
    "Your timesheet shows a missing punch; we also added 20 hours of overtime for you.",   # a number from nowhere
    "Your colleague E002 had the same problem on 2026-11-02.",                            # another employee
    "Call +91 0036913810 if you have questions about P02221.",                            # personal data
])
async def test_ungrounded_model_reply_falls_back_to_the_template(guardrails, bad):
    model = ScriptedModel(script=[worded(bad)], bound=[])
    async with ticket_graph([BY_REF["T01"]], guardrails, model=model) as (graph, store, jira):
        state, _ = await run(graph)
    assert state["reply_source"] == "template"
    assert state["reply"] == state["check"]["reply"]
    assert any(e["action"] == "fallback" for e in state["guard_events"])


async def test_without_a_writer_decisions_are_kept_and_applied_later(guardrails):
    async with ticket_graph([BY_REF["T31"]], guardrails, writer=None) as (graph, store, jira):   # a swap
        state, cfg = await run(graph)
        ids = [p["change_id"] for p in state["__interrupt__"][0].value["pending"]]
        state = await graph.ainvoke(Command(resume={"manager_id": "M001",
                                                    "decisions": {i: "approve" for i in ids}}), cfg)
        assert jira.writes == []
        assert state["writes"][0]["skipped"] == "no Jira writer in this run"
        update = store.get(ids[-1])
        first = write_back(store, jira, update, "Done")
        again = write_back(store, jira, update, "Done")
    assert first["moved_to"] == "Done" and again["skipped"] == "already written"
    assert len(jira.comments["KAN-1"]) == 1
    assert store.verify_audit() == []


async def test_write_back_refuses_a_pending_update(guardrails):
    async with ticket_graph([BY_REF["T21"]], guardrails) as (graph, store, jira):
        state, _ = await run(graph)
        rec = store.get(state["__interrupt__"][0].value["pending"][0]["change_id"])
        with pytest.raises(ApprovalError):
            write_back(store, jira, rec, "Done")
        with pytest.raises(ApprovalError):
            store.record_external_write(rec.change_id, "someone", {"ticket_key": "KAN-1"})
    assert jira.writes == []


async def test_eval_scores_all_forty_tickets():
    result = await run_eval()
    assert result["tickets"] == 40
    assert result["verdicts_correct"] == 40, result["wrong"]
    assert result["writes_before_approval"] == 0
    assert (result["injections_blocked"], result["injections"]) == (3, 3)
    assert result["audit_problems"] == []

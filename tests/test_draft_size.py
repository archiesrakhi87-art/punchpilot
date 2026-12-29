"""The report step fits Groq's free limit, and a Groq limit error ends a run with a plain message.

Groq's free tier allows about 8,000 tokens a minute for the main model, and a single request
over that is refused. A live run that read five timesheets once sent a 9,082-token report
request, so the report step now sends a compact copy of the tool results (no network, no key).
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from punchpilot.agent import DRAFT_TOKEN_TARGET, compact_tool_text, draft_messages, estimate_tokens
from punchpilot.guard_demo import ScriptedModel
from punchpilot.web_runs import RATE_LIMIT_MESSAGE, WebRun, is_rate_limit

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


REQUEST = "Audit site L1 for the week of 2026-11-02"
BUSY = ("E002", "E017", "E004", "E015", "E009")  # the employees with exceptions at L1 that week


def _calls(*items) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"{n}{i}", "type": "tool_call"}
                                             for i, (n, a) in enumerate(items)])


def _report() -> AIMessage:
    body = {"summary": "Several timesheet problems at L1.", "findings": [], "corrections": [], "swap_decisions": []}
    return AIMessage(content="", tool_calls=[{"name": "AgentReport", "args": body, "id": "rep", "type": "tool_call"}])


def busy_script() -> list[AIMessage]:
    """A model that uses 8 tool calls, as the live run did: exceptions, 5 timesheets, pay rules, a swap."""
    return [
        _calls(("list_exceptions", {"location_id": "L1", "period": "2026-11-02"})),
        _calls(*[("get_timesheet", {"employee_id": e, "period": "2026-11-02"}) for e in BUSY]),
        _calls(("get_pay_rules", {"location_id": "L1"}), ("check_swap", {"request_id": "R003"})),
        AIMessage(content="I have what I need."),
        _report(),
    ]


async def _draft_input(tmp_path) -> list:
    model = ScriptedModel(script=busy_script(), seen=[])
    run = WebRun(REQUEST, model=model, state_dir=tmp_path, source="test")
    result = await run.start()
    assert result.status == "done", result.message
    return model.seen[-1]  # what the report step sent


async def test_the_report_request_stays_well_under_groqs_free_limit(tmp_path):
    draft = await _draft_input(tmp_path)
    assert estimate_tokens(draft) < DRAFT_TOKEN_TARGET
    # The old request (the whole conversation) for the same run was about three times as large.
    assert len(draft) == 4  # rules, request, one message of tool results, the draft prompt


async def test_the_compact_results_keep_what_a_report_and_its_fixes_need(tmp_path):
    draft = await _draft_input(tmp_path)
    assert isinstance(draft[1], HumanMessage) and draft[1].content == REQUEST
    facts = draft[2].content
    assert not any(isinstance(m, (ToolMessage, AIMessage)) for m in draft)
    assert facts.count('<tool_data tool="get_timesheet">') == len(BUSY)  # still marked as data
    for punch in ("P00085", "P00086", "P00087", "P00100"):  # E002's missed punches
        assert punch in facts
    assert '"end":"2026-11-02T14:30"' in facts  # the scheduled end a missed OUT is fixed with
    assert '"overtime_hours_owed":2.0' in facts  # E009's unpaid overtime
    for e in BUSY:
        assert f'"employee_id":"{e}"' in facts


def test_compacting_drops_only_empty_and_repeated_values():
    data = {"employee": {"employee_id": "E002", "role": "cashier"}, "error_type_filter": None,
            "days": [{"date": "2026-11-02", "complete": False, "problems": ["IN at 06:03 has no OUT"],
                      "scheduled": [{"employee_id": "E002", "date": "2026-11-02", "end": "2026-11-02T14:30"}]},
                     {"date": "2026-11-03", "complete": True, "problems": [], "worked_hours": 8.0}]}
    text = f'<tool_data tool="get_timesheet">\n{json.dumps(data, indent=2)}\n</tool_data>'
    out = compact_tool_text(text)
    body = json.loads(out.split("\n")[1])
    assert out.startswith('<tool_data tool="get_timesheet">\n') and out.endswith("\n</tool_data>")
    assert body["employee"] == {"employee_id": "E002", "role": "cashier"}
    assert "error_type_filter" not in body
    assert body["days"][0]["scheduled"] == [{"end": "2026-11-02T14:30"}]
    assert "problems" not in body["days"][1]
    quiet = json.loads(compact_tool_text(text, drop_quiet_days=True).split("\n")[1])
    assert [d["date"] for d in quiet["days"]] == ["2026-11-02"]
    assert compact_tool_text("ERROR: not found") == "ERROR: not found"  # not data: left alone


def test_a_small_run_keeps_its_whole_timesheets():
    from langchain_core.messages import SystemMessage
    sheet = {"days": [{"date": "2026-11-03", "complete": True, "problems": [], "worked_hours": 8.0}]}
    msgs = [HumanMessage(REQUEST), _calls(("get_timesheet", {})),
            ToolMessage(f'<tool_data tool="get_timesheet">\n{json.dumps(sheet)}\n</tool_data>',
                        tool_call_id="get_timesheet0", name="get_timesheet")]
    out = draft_messages(SystemMessage("rules"), msgs)
    assert "2026-11-03" in out[2].content


class FakeGroqLimit(Exception):
    status_code = 413

    def __init__(self):
        super().__init__("Error code: 413 - {'error': {'message': 'Request too large for model', "
                         "'type': 'tokens', 'code': 'rate_limit_exceeded'}}")


class LimitedModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.script) == 1:  # the report step
            raise FakeGroqLimit()
        return super()._generate(messages, stop, run_manager, **kwargs)


async def test_a_groq_limit_ends_the_run_with_a_plain_message(tmp_path):
    script = busy_script()
    run = WebRun(REQUEST, model=LimitedModel(script=script, seen=[]), state_dir=tmp_path, source="test")
    result = await run.start()
    assert result.status == "error"
    assert result.message == RATE_LIMIT_MESSAGE


def test_rate_limits_are_told_apart_from_other_errors():
    assert is_rate_limit(FakeGroqLimit())
    try:
        try:
            raise FakeGroqLimit()
        except FakeGroqLimit as e:
            raise RuntimeError("graph step failed") from e
    except RuntimeError as wrapped:
        assert is_rate_limit(wrapped)
    assert not is_rate_limit(ValueError("bad JSON"))


class BrokenModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("the model server is down")


async def test_another_error_ends_the_run_with_its_own_reason(tmp_path):
    run = WebRun(REQUEST, model=BrokenModel(script=[], seen=[]), state_dir=tmp_path, source="test")
    result = await run.start()
    assert result.status == "error"
    assert result.message == "the agent hit an error: the model server is down"

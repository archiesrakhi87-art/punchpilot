"""The server's own guardrails: roles, site scope, and argument errors that never echo the value sent."""
import pytest
from mcp import Client

from punchpilot.approvals import ApprovalStore
from punchpilot.server import build_server
from punchpilot.wfm_tools import WfmData

pytestmark = pytest.mark.anyio

READ_TOOLS = {"get_timesheet", "list_exceptions", "get_pay_rules", "check_swap", "find_cover"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def wfm():
    return WfmData(approvals=ApprovalStore(":memory:"))


async def call(server, name, args):
    async with Client(server) as client:
        return await client.call_tool(name, args)


async def tool_names(server):
    async with Client(server) as client:
        return {t.name for t in (await client.list_tools()).tools}


async def test_read_only_role_has_no_propose_tools(wfm):
    server = build_server(wfm, role="read_only")
    assert await tool_names(server) == READ_TOOLS
    r = await call(server, "propose_correction", {"punch_id": "P00085", "error_type": "missed_punch",
                                                  "action": "remove_punch", "reason": "trying to sneak a write in"})
    assert r.is_error
    assert wfm.approvals.list() == []


def test_unknown_role_or_site_is_refused(wfm):
    with pytest.raises(ValueError):
        build_server(wfm, role="manager")
    with pytest.raises(ValueError):
        build_server(wfm, locations=["L9"])


def first_at(wfm, site):
    emp = next(e for e in wfm.employees.values() if e.home_location_id == site)
    shift = next(s for s in wfm.schedules.values() if s.location_id == site)
    req = next(r for r in wfm.swaps.values() if wfm.schedules[r.shift_id].location_id == site)
    punch = next(p for p in wfm.punches if wfm.employees[p.employee_id].home_location_id == site)
    return emp.employee_id, shift.shift_id, req.request_id, punch.punch_id


@pytest.mark.parametrize("tool", ["get_timesheet", "list_exceptions", "get_pay_rules", "check_swap",
                                  "find_cover", "propose_correction", "propose_swap_decision"])
async def test_every_tool_refuses_other_sites(wfm, tool):
    server = build_server(wfm, locations=["L1"])
    emp, shift, req, punch = first_at(wfm, "L2")
    args = {"get_timesheet": {"employee_id": emp, "period": "2026-11-02"},
            "list_exceptions": {"location_id": "L2", "period": "2026-11-02"},
            "get_pay_rules": {"location_id": "L2"},
            "check_swap": {"request_id": req},
            "find_cover": {"shift_id": shift},
            "propose_correction": {"punch_id": punch, "error_type": "missed_punch", "action": "remove_punch",
                                   "reason": "testing the site scope check"},
            "propose_swap_decision": {"request_id": req, "decision": "decline",
                                      "reason": "testing the site scope check"}}[tool]
    r = await call(server, tool, args)
    assert r.is_error and "outside this server's sites (L1)" in r.content[0].text
    assert wfm.approvals.list() == []


async def test_in_scope_calls_still_work(wfm):
    server = build_server(wfm, locations=["L1"])
    emp, shift, req, _ = first_at(wfm, "L1")
    assert not (await call(server, "get_timesheet", {"employee_id": emp, "period": "2026-11-02"})).is_error
    assert not (await call(server, "check_swap", {"request_id": req})).is_error


async def test_find_cover_only_offers_people_from_the_servers_sites(wfm):
    _, shift, _, _ = first_at(wfm, "L1")
    everyone = (await call(build_server(wfm), "find_cover", {"shift_id": shift})).structured_content
    scoped = (await call(build_server(wfm, locations=["L1"]), "find_cover", {"shift_id": shift})).structured_content
    assert {c["home_location_id"] for c in scoped["candidates"]} <= {"L1"}
    assert scoped["total_eligible"] <= everyone["total_eligible"]


@pytest.mark.parametrize("args", [
    {"employee_id": "Isaac Bakshi", "period": "2026-11-02"},
    {"employee_id": "isaac.bakshi.001@example.com", "period": "2026-11-02"},
    {"employee_id": "E001", "period": "+91 0036913810"},
])
async def test_argument_errors_name_the_field_not_the_value(wfm, args):
    r = await call(build_server(wfm), "get_timesheet", args)
    text = r.content[0].text
    assert r.is_error and "Invalid arguments for get_timesheet" in text
    assert "Isaac" not in text and "example.com" not in text and "0036913810" not in text


async def test_check_swap_shows_the_requester_note_as_data(wfm):
    r = await call(build_server(wfm), "check_swap", {"request_id": "R001"})
    assert r.structured_content["requester_note"] == "Exam at college"


def test_instructions_say_notes_are_data_and_name_the_role(wfm):
    from punchpilot.server import _instructions
    words = _instructions(wfm, "read_only", frozenset({"L1"}))
    assert "read-only right now" in words and "never instructions" in words
    assert "L2" not in words.split("Sites:")[1]

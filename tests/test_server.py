"""The wfm-mcp server, called the way an MCP client calls it.

Most tests connect the SDK's Client to the server in the same process. The
last one starts the server as a separate program over stdio, which is how
Claude Desktop and the MCP Inspector run it.
"""
import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from shiftsense.server import build_server
from shiftsense.wfm_tools import WfmData

pytestmark = pytest.mark.anyio

EXPECTED_TOOLS = {"get_timesheet", "list_exceptions", "get_pay_rules", "check_swap", "find_cover"}
SRC_DIR = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def wfm():
    return WfmData()


@pytest.fixture(scope="module")
def server(wfm):
    return build_server(wfm)


async def call(server, name, args):
    async with Client(server) as client:
        return await client.call_tool(name, args)


async def test_server_lists_five_read_only_tools(server):
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.annotations.read_only_hint is True
        assert t.annotations.destructive_hint is False
        assert t.output_schema, f"{t.name} has no output schema"
        assert t.description


async def test_no_write_or_approve_tool_is_exposed(server):
    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert not any(word in n for n in names for word in ("approve", "propose", "update", "delete", "write"))


async def test_instructions_say_synthetic_and_list_periods(server, wfm):
    async with Client(server) as client:
        text = client.instructions
    assert "synthetic" in text and "read-only" in text
    assert all(p.isoformat() in text for p in wfm.periods)


async def test_get_timesheet_tool(server, wfm):
    r = await call(server, "get_timesheet", {"employee_id": "E010", "period": "2026-11-02"})
    assert not r.is_error
    assert r.structured_content == wfm.get_timesheet("E010", "2026-11-02").model_dump(mode="json")


async def test_list_exceptions_tool(server, wfm):
    r = await call(server, "list_exceptions",
                   {"location_id": "L2", "period": "2026-11-09", "error_type": "short_rest"})
    assert not r.is_error
    expected = wfm.list_exceptions("L2", "2026-11-09", "short_rest").model_dump(mode="json")
    assert r.structured_content == expected


async def test_get_pay_rules_tool(server, wfm):
    r = await call(server, "get_pay_rules", {"location_id": "L3"})
    assert not r.is_error
    assert r.structured_content == wfm.get_pay_rules("L3").model_dump(mode="json")


async def test_check_swap_tool(server, wfm):
    r = await call(server, "check_swap", {"request_id": "R001"})
    assert not r.is_error
    assert r.structured_content == wfm.check_swap("R001").model_dump(mode="json")


async def test_find_cover_tool(server, wfm):
    r = await call(server, "find_cover", {"shift_id": "S0300", "limit": 3})
    assert not r.is_error
    assert r.structured_content == wfm.find_cover("S0300", 3).model_dump(mode="json")
    assert r.structured_content["returned"] <= 3


@pytest.mark.parametrize("name, args", [
    ("get_timesheet", {"employee_id": "Asha Rao", "period": "2026-11-02"}),   # a name, not an id
    ("get_timesheet", {"employee_id": "E010", "period": "last week"}),
    ("list_exceptions", {"location_id": "L1", "period": "2026-11-02", "limit": 500}),
    ("list_exceptions", {"location_id": "L1", "period": "2026-11-02", "error_type": "late"}),
    ("check_swap", {"request_id": "1; DROP TABLE"}),
    ("find_cover", {"shift_id": "S0001", "limit": 50}),
    ("get_pay_rules", {}),
])
async def test_typed_inputs_reject_bad_arguments(server, name, args):
    r = await call(server, name, args)
    assert r.is_error


@pytest.mark.parametrize("name, args, hint", [
    ("get_timesheet", {"employee_id": "E999", "period": "2026-11-02"}, "E060"),
    ("get_timesheet", {"employee_id": "E010", "period": "2026-11-03"}, "2026-11-02"),
    ("get_pay_rules", {"location_id": "L7"}, "L1"),
    ("check_swap", {"request_id": "R999"}, "R040"),
    ("find_cover", {"shift_id": "S9999"}, "S0001"),
])
async def test_unknown_ids_get_a_helpful_error(server, name, args, hint):
    r = await call(server, name, args)
    assert r.is_error
    assert hint in r.content[0].text


async def test_server_runs_over_stdio():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH")]))}
    params = StdioServerParameters(command=sys.executable, args=["-m", "shiftsense.server"], env=env)
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        r = await client.call_tool("get_pay_rules", {"location_id": "L1"})
    assert names == EXPECTED_TOOLS
    assert not r.is_error and r.structured_content["location_name"] == "Riverside Store"

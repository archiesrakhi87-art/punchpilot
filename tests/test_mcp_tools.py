"""The small adapter that hands wfm-mcp tools to LangChain."""
import json

import pytest
from mcp import Client

from punchpilot.approvals import ApprovalStore
from punchpilot.mcp_tools import McpToolbox
from punchpilot.server import build_server
from punchpilot.wfm_tools import WfmData

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def server():
    return build_server(WfmData(approvals=ApprovalStore(":memory:")))


async def test_toolbox_sorts_read_and_propose_tools(server):
    async with Client(server) as client:
        box = await McpToolbox.load(client)
    assert len(box.tools) == 8
    assert box.read_only_names == {"get_timesheet", "list_exceptions", "get_pay_rules", "check_swap", "find_cover"}


async def test_langchain_tool_keeps_the_mcp_schema_and_returns_json(server):
    async with Client(server) as client:
        box = await McpToolbox.load(client)
        tool = box.langchain_tool("get_pay_rules")
        assert tool.args_schema["properties"]["location_id"]["pattern"] == r"^L\d+$"
        out = json.loads(await tool.ainvoke({"location_id": "L1"}))
    assert out["location_name"] == "Riverside Store"


async def test_errors_come_back_as_text_and_nulls_are_dropped(server):
    async with Client(server) as client:
        box = await McpToolbox.load(client)
        bad = await box.langchain_tool("get_pay_rules").ainvoke({"location_id": "L9"})
        ok = await box.call("list_exceptions", {"location_id": "L1", "period": "2026-11-02", "error_type": None})
        missing = await box.call("approve", {"change_id": "C0001"})
    assert bad.startswith("ERROR:") and "L1" in bad
    assert ok.ok and ok.data["total_found"] == 9
    assert not missing.ok and "unknown tool" in missing.text

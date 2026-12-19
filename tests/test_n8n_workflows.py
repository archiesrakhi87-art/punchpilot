"""The n8n workflows in n8n/ stay in step with the wfm-mcp server.

These tests can't run n8n itself. They check that each file is valid JSON,
that its nodes are wired the way n8n expects, and that every tool a workflow
asks for really exists on the server.
"""
import json
from pathlib import Path

import pytest

from shiftsense.server import build_server

N8N_DIR = Path(__file__).resolve().parents[1] / "n8n"
WORKFLOWS = sorted(N8N_DIR.glob("*.json"))
MCP_NODE = "@n8n/n8n-nodes-langchain.mcpClientTool"
AGENT_NODE = "@n8n/n8n-nodes-langchain.agent"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def server_tools():
    import anyio
    from mcp import Client

    async def names():
        async with Client(build_server()) as client:
            return {t.name for t in (await client.list_tools()).tools}

    return anyio.run(names)


def test_there_are_two_workflows():
    assert [p.name for p in WORKFLOWS] == ["shift_swap_request.json", "weekly_timesheet_audit.json"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_connections_point_at_real_nodes(path):
    wf = load(path)
    names = [n["name"] for n in wf["nodes"]]
    assert len(names) == len(set(names)), "node names must be unique"
    assert len({n["id"] for n in wf["nodes"]}) == len(names), "node ids must be unique"
    for src, kinds in wf["connections"].items():
        assert src in names
        for kind, outputs in kinds.items():
            for out in outputs:
                for target in out:
                    assert target["node"] in names
                    assert target["type"] == kind


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_agent_has_a_model_and_the_mcp_tools(path):
    wf = load(path)
    by_name = {n["name"]: n for n in wf["nodes"]}
    agent = next(n for n in wf["nodes"] if n["type"] == AGENT_NODE)
    feeds = {(kind, src) for src, kinds in wf["connections"].items()
             for kind, outputs in kinds.items() for out in outputs for t in out if t["node"] == agent["name"]}
    kinds = {k for k, _ in feeds}
    assert {"main", "ai_languageModel", "ai_tool"} <= kinds
    tool_sources = [by_name[s] for k, s in feeds if k == "ai_tool"]
    assert [n["type"] for n in tool_sources] == [MCP_NODE]
    assert agent["parameters"]["options"]["maxIterations"] <= 8


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_mcp_node_uses_http_and_only_real_tools(path, server_tools):
    node = next(n for n in load(path)["nodes"] if n["type"] == MCP_NODE)
    p = node["parameters"]
    assert p["endpointUrl"].endswith("/mcp")
    assert p["serverTransport"] == "httpStreamable"
    assert p["include"] == "selected"
    assert p["includeTools"] and set(p["includeTools"]) <= server_tools


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_no_credentials_or_secrets_are_stored(path):
    text = path.read_text(encoding="utf-8").lower()
    wf = load(path)
    assert all("credentials" not in n for n in wf["nodes"])
    for word in ("api_key", "apikey", "password", "token", "gsk_"):
        assert word not in text

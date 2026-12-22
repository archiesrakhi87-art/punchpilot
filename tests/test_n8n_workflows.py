"""The n8n workflows in n8n/ stay in step with the wfm-mcp server.

These tests can't run n8n itself. They check that each file is valid JSON,
that its nodes are wired the way n8n expects, and that every tool a workflow
asks for really exists on the server.
"""
import json
from pathlib import Path

import pytest

from punchpilot.server import build_server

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


def test_there_are_four_workflows():
    assert [p.name for p in WORKFLOWS] == ["jira_daily_sweep.json", "jira_ticket_triage.json",
                                           "shift_swap_request.json", "weekly_timesheet_audit.json"]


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
    assert not any(t.startswith("propose") for t in p["includeTools"]), "n8n agents only read"
    assert p["authentication"] == "bearerAuth", "wfm-mcp over HTTP needs its bearer secret"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_no_credentials_or_secrets_are_stored(path):
    text = path.read_text(encoding="utf-8").lower()
    wf = load(path)
    assert all("credentials" not in n for n in wf["nodes"])
    for word in ("api_key", "apikey", "password", "token", "gsk_"):
        assert word not in text


# ---------------------------------------------------------------- the Jira workflows (phase 5)

JIRA_WORKFLOWS = [p for p in WORKFLOWS if p.stem.startswith("jira_")]
JIRA_WRITES = {"Post the reply", "Move to Done", "Label needs-human"}


def _edges(wf):
    """(source, output index, target) for every main connection."""
    return [(src, i, t["node"]) for src, kinds in wf["connections"].items()
            for i, out in enumerate(kinds.get("main", [])) for t in out]


def _upstream(wf, name):
    parents = {}
    for src, _, dst in _edges(wf):
        parents.setdefault(dst, set()).add(src)
    seen, todo = set(), [name]
    while todo:
        for p in parents.get(todo.pop(), ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


@pytest.mark.parametrize("path", JIRA_WORKFLOWS, ids=lambda p: p.stem)
def test_jira_is_written_only_after_the_manager_answers(path):
    wf = load(path)
    by_name = {n["name"]: n for n in wf["nodes"]}
    writers = {n["name"] for n in wf["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"
               or (n["type"] == "n8n-nodes-base.jira" and n["parameters"].get("operation") != "getAll")}
    assert writers == JIRA_WRITES
    for name in writers:
        assert {"Ask the manager", "Approved?"} <= _upstream(wf, name), name
        assert by_name[name]["parameters"]["url"].startswith("={{ $('Settings').item.json.jira_site }}/rest/api/3/issue/")
    edges = _edges(wf)
    assert ("Approved?", 0, "Post the reply") in edges and ("Post the reply", 0, "Move to Done") in edges
    assert ("Approved?", 1, "Label needs-human") in edges
    assert by_name["Ask the manager"]["parameters"]["operation"] == "sendAndWait"


@pytest.mark.parametrize("path", JIRA_WORKFLOWS, ids=lambda p: p.stem)
def test_flagged_or_unlabelled_tickets_never_reach_the_agent(path):
    wf = load(path)
    edges = _edges(wf)
    assert ("Can the agent check it?", 0, "AI Agent") in edges
    assert ("Can the agent check it?", 1, "Tell the manager") in edges
    assert not any(src == "Tell the manager" for src, _, _ in edges), "a flagged ticket gets no Jira write"
    screen = next(n for n in wf["nodes"] if n["name"] == "Read labels and screen text")
    assert "labels" in screen["parameters"]["jsCode"] and "INJECTION" in screen["parameters"]["jsCode"]


def test_the_webhook_checks_its_signature_first():
    wf = load(N8N_DIR / "jira_ticket_triage.json")
    assert ("Jira webhook", 0, "Check signature") in _edges(wf)
    code = next(n for n in wf["nodes"] if n["name"] == "Check signature")["parameters"]["jsCode"]
    assert "timingSafeEqual" in code and "$env.PUNCHPILOT_JIRA_WEBHOOK_SECRET" in code


def test_the_sweep_only_reads_jira_before_approval():
    wf = load(N8N_DIR / "jira_daily_sweep.json")
    search = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.jira")
    assert search["parameters"]["operation"] == "getAll" and search["parameters"]["limit"] <= 10

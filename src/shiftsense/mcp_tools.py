"""Turn the wfm-mcp tools into LangChain tools for the LangGraph agent.

The build plan names the langchain-mcp-adapters package for this. Its
current release needs the MCP SDK below version 2, and wfm-mcp is built on
SDK version 2 (MCPServer), so the two can't be installed together. This
small adapter does the same job with the SDK's own Client:

  - list the server's tools once,
  - wrap each one as a LangChain StructuredTool whose argument schema is the
    tool's own MCP input schema, so the model sees the same types and
    patterns as any other MCP client,
  - send each call over MCP and hand the model the structured answer as JSON,
    or the server's error text so it can fix its input.

The agent graph decides which tools the model may see (read tools only);
this module just moves calls back and forth.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import Client
from mcp.types import Tool


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    data: dict[str, Any] | None  # the tool's structured answer when ok
    text: str  # the answer as text, or the error message


class McpToolbox:
    """An open MCP client plus the tools its server offers."""

    def __init__(self, client: Client, tools: list[Tool]):
        self.client = client
        self.tools = {t.name: t for t in tools}

    @classmethod
    async def load(cls, client: Client) -> "McpToolbox":
        return cls(client, list((await client.list_tools()).tools))

    @property
    def read_only_names(self) -> set[str]:
        """Tools the server marks read-only (readOnlyHint=true)."""
        return {n for n, t in self.tools.items() if t.annotations and t.annotations.read_only_hint}

    async def call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name not in self.tools:
            return ToolOutcome(False, None, f"unknown tool {name!r}")
        clean = {k: v for k, v in args.items() if v is not None}  # models often send null for optional fields
        result = await self.client.call_tool(name, clean)
        text = "\n".join(getattr(c, "text", "") for c in result.content).strip()
        if result.is_error:
            return ToolOutcome(False, None, text or "the tool returned an error")
        data = result.structured_content
        return ToolOutcome(True, data, json.dumps(data) if data is not None else text)

    def langchain_tool(self, name: str) -> StructuredTool:
        tool = self.tools[name]

        async def _run(**kwargs: Any) -> str:
            outcome = await self.call(name, kwargs)
            return outcome.text if outcome.ok else f"ERROR: {outcome.text}"

        return StructuredTool.from_function(
            coroutine=_run, name=name, description=tool.description or name,
            args_schema=tool.input_schema,
        )

    def langchain_tools(self, names: set[str] | None = None) -> list[StructuredTool]:
        return [self.langchain_tool(n) for n in sorted(self.tools) if names is None or n in names]

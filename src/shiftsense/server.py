"""wfm-mcp: the ShiftSense MCP server (phase 2).

It puts the phase 1 data and rule engine behind five read-only tools that
any MCP client can call (the MCP Inspector, Claude Desktop, or the LangGraph
agent in phase 3):

  get_timesheet(employee_id, period)    punches and planned shifts for one person, one week
  list_exceptions(location_id, period)  errors the rule engine found, max 200 rows
  get_pay_rules(location_id)            the rule set for one site
  check_swap(request_id)                pass or fail per rule for one swap request
  find_cover(shift_id)                  up to 5 people who could take a shift without breaking a rule

Built with MCPServer from the official MCP Python SDK (the SDK's new name for
FastMCP). Inputs are typed and checked before any tool runs. Answers name
people only by employee id and pass through masking. Nothing here changes
data; the propose tools and the approval queue come in phase 3.

Run:  python -m shiftsense.server                          (stdio, for Claude Desktop and the Inspector)
      python -m shiftsense.server --transport streamable-http --port 8000
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import data as d
from .rules import DEFAULT_RULES_PATH
from .wfm_tools import (
    MAX_COVER_NAMES,
    MAX_EXCEPTION_ROWS,
    CoverList,
    ExceptionList,
    PayRulesInfo,
    SwapCheck,
    Timesheet,
    ToolInputError,
    WfmData,
)

SERVER_NAME = "wfm-mcp"

# Typed inputs. The client sees these patterns in each tool's input schema,
# and the server rejects anything that does not match before the tool runs.
EmployeeId = Annotated[str, Field(pattern=r"^E\d{3}$", description="Employee id, for example E010")]
LocationId = Annotated[str, Field(pattern=r"^L\d+$", description="Site id: L1, L2 or L3")]
Period = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$",
                              description="Pay week, given as the Monday it starts, for example 2026-11-02")]
RequestId = Annotated[str, Field(pattern=r"^R\d{3}$", description="Swap request id, for example R001")]
ShiftId = Annotated[str, Field(pattern=r"^S\d{4}$", description="Planned shift id, for example S0001")]
ErrorType = Literal["missed_punch", "overlapping_punches", "unpaid_overtime",
                    "missed_meal_break", "short_rest", "over_weekly_limit"]

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def _instructions(wfm: WfmData) -> str:
    periods = ", ".join(p.isoformat() for p in wfm.periods)
    sites = ", ".join(f"{k} ({v['name']})" for k, v in sorted(wfm.locations.items()))
    return (
        "ShiftSense workforce data server. All data is synthetic. "
        "Every tool is read-only: nothing you call here changes a timesheet, a schedule or pay. "
        "People appear only as employee ids such as E010; names and contact details are never returned. "
        f"Pay periods are weeks, given by their Monday: {periods}. Sites: {sites}. "
        "Use list_exceptions to find errors, get_timesheet to see the punches behind one, "
        "get_pay_rules for the rule that applies, check_swap for a swap request and find_cover for a shift. "
        "Base every claim on a tool result and cite its punch, shift or request ids."
    )


def build_server(wfm: WfmData | None = None) -> MCPServer:
    """Make the server. Pass a WfmData to use other data (the tests do this)."""
    wfm = wfm or WfmData()
    mcp = MCPServer(name=SERVER_NAME, title="ShiftSense workforce data", version="0.2.0",
                    instructions=_instructions(wfm))

    def run(fn, *args):
        try:
            return fn(*args)
        except ToolInputError as e:
            raise ToolError(str(e)) from e

    @mcp.tool(annotations=READ_ONLY)
    def get_timesheet(employee_id: EmployeeId, period: Period) -> Timesheet:
        """Punches, planned shifts, worked hours and paid hours for one employee in one pay week.

        Days with a missing punch show complete=false and worked_hours=null, with the problem in plain words.
        """
        return run(wfm.get_timesheet, employee_id, period)

    @mcp.tool(annotations=READ_ONLY)
    def list_exceptions(location_id: LocationId, period: Period, error_type: ErrorType | None = None,
                        limit: Annotated[int, Field(ge=1, le=MAX_EXCEPTION_ROWS)] = MAX_EXCEPTION_ROWS
                        ) -> ExceptionList:
        """Timesheet errors the rule engine found at one site in one pay week (plain Python, exact maths).

        Each row names the error type, the employee id, the date (the Monday for weekly errors), a plain-words
        detail and the punch ids to check it against. At most 200 rows per call; truncated=true means more exist.
        """
        return run(wfm.list_exceptions, location_id, period, error_type, limit)

    @mcp.tool(annotations=READ_ONLY)
    def get_pay_rules(location_id: LocationId) -> PayRulesInfo:
        """The pay and scheduling rules for one site: overtime, meal break and rest between shifts."""
        return run(wfm.get_pay_rules, location_id)

    @mcp.tool(annotations=READ_ONLY)
    def check_swap(request_id: RequestId) -> SwapCheck:
        """Check one shift swap request: pass or fail for availability, skill, weekly hour limit and rest.

        The recommendation is approve only when every check passes. It is a recommendation; nothing is changed.
        """
        return run(wfm.check_swap, request_id)

    @mcp.tool(annotations=READ_ONLY)
    def find_cover(shift_id: ShiftId,
                   limit: Annotated[int, Field(ge=1, le=MAX_COVER_NAMES)] = MAX_COVER_NAMES) -> CoverList:
        """Up to 5 employees who could take a planned shift without breaking a rule.

        Same-site people come first, then those with the most hours left under their weekly limit.
        """
        return run(wfm.find_cover, shift_id, limit)

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the wfm-mcp server over the ShiftSense data.")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data", default=str(d.DEFAULT_DATA_DIR), help="folder with the generated CSVs")
    ap.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="path to pay_rules.yaml")
    args = ap.parse_args()

    server = build_server(WfmData(Path(args.data), Path(args.rules)))
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()

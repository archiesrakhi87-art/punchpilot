"""The manager's side of the approval queue, from the terminal.

The agent can only add pending changes. This is where a person looks at them
and decides, outside the agent and outside the MCP server:

    python -m punchpilot.manager list                      pending changes
    python -m punchpilot.manager list --status all         everything, with who decided
    python -m punchpilot.manager show C0001                before, after, reason and checks
    python -m punchpilot.manager approve C0001 --manager M001 --note "checked with the supervisor"
    python -m punchpilot.manager reject  C0001 --manager M001 --note "employee left early that day"
    python -m punchpilot.manager verify                    check the audit log has not been tampered with

Use --db to point at another queue file. Phase 6 replaces this with the
Manager tab of the demo page.

Phase 4: a manager may only decide changes at their own sites, as listed
under roles.managers in config/guardrails.yaml (made-up ids such as M001).
"""
from __future__ import annotations

import argparse
import json

from .envfile import load_env_file
from . import data as d
from .approvals import ApprovalError, ApprovalStore, ChangeRecord, change_site
from .guardrails import RolePolicy, load_guardrail_config


def _line(r: ChangeRecord) -> str:
    who = f" by {r.decided_by}" if r.decided_by else ""
    return f"{r.change_id}  {r.status}{who}  {r.kind}  {r.target_id}  {r.error_type or ''}  {json.dumps(r.payload)}"


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    ap = argparse.ArgumentParser(description="Review the PunchPilot approval queue.")
    ap.add_argument("--db", default=None, help="queue file (default: $PUNCHPILOT_APPROVALS_DB or data/approvals.db)")
    ap.add_argument("--data", default=str(d.DEFAULT_DATA_DIR), help="folder with employees.csv (for each change's site)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="list changes")
    ls.add_argument("--status", choices=["pending", "approved", "rejected", "all"], default="pending")
    sh = sub.add_parser("show", help="show one change in full")
    sh.add_argument("change_id")
    sub.add_parser("verify", help="check the audit log's hash chain against the queue")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} one pending change")
        p.add_argument("change_id")
        p.add_argument("--manager", required=True, help="your manager id, for the audit log")
        p.add_argument("--note", default="")
    args = ap.parse_args(argv)

    store = ApprovalStore(args.db)
    try:
        if args.cmd == "list":
            rows = store.list(None if args.status == "all" else args.status)
            for r in rows:
                print(_line(r))
            print(f"{len(rows)} change(s)")
        elif args.cmd == "show":
            print(json.dumps(store.get(args.change_id).model_dump(), indent=2))
        elif args.cmd == "verify":
            problems = store.verify_audit()
            for p in problems:
                print(f"PROBLEM: {p}")
            print(f"Audit log: {len(store.audit_log())} entries, "
                  f"{'no problems found' if not problems else str(len(problems)) + ' problem(s)'}")
            return 1 if problems else 0
        else:
            policy = RolePolicy.from_config(load_guardrail_config())
            sites = {e.employee_id: e.home_location_id for e in d.load_employees(args.data).values()}
            problem = policy.manager_problem(args.manager, change_site(store.get(args.change_id), sites))
            if problem:
                raise ApprovalError(problem)
            current = store.get(args.change_id)
            if args.cmd == "approve" and current.kind == "ticket_update":
                for cid in current.payload.get("linked_change_ids", []):
                    status = store.get(cid).status
                    if status != "approved":
                        raise ApprovalError(f"{args.change_id} answers {current.target_id} with a fix that is "
                                            f"{status}: decide {cid} first")
            r = store.decide(args.change_id, args.cmd, args.manager, args.note)
            print(_line(r))
    except ApprovalError as e:
        print(f"Error: {e}")
        return 1
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

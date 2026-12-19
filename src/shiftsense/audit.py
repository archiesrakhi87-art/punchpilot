"""Run the rule engine on the data and score it against the answer keys.

Run:  python -m shiftsense.audit                (reads data/)
      python -m shiftsense.audit --data some/folder --show-findings
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from pathlib import Path

from . import data as d
from .checks import ERROR_TYPES, run_all_checks
from .rules import DEFAULT_RULES_PATH, load_rules
from .swaps import check_swap


def score_timesheets(data_dir: Path, rules_path: Path = DEFAULT_RULES_PATH) -> dict:
    """Compare findings with the planted answer key. Returns a small report dict."""
    rules = load_rules(rules_path)
    employees = d.load_employees(data_dir)
    findings = run_all_checks(d.load_punches(data_dir), employees, d.load_pay_summary(data_dir), rules)
    planted = {(r["error_type"], r["employee_id"], date.fromisoformat(r["date"]))
               for r in d.load_answer_key(data_dir)}
    found = {f.key for f in findings}
    return {
        "findings": findings,
        "planted": planted,
        "found": found & planted,
        "missed": planted - found,
        "extra": found - planted,
    }


def score_swaps(data_dir: Path, rules_path: Path = DEFAULT_RULES_PATH) -> dict:
    rules = load_rules(rules_path)
    employees = d.load_employees(data_dir)
    schedules = d.load_schedules(data_dir)
    key = {r["request_id"]: r for r in d.load_answer_key(data_dir, "answer_key_swaps.csv")}
    right, wrong = [], []
    for req in d.load_swap_requests(data_dir):
        res = check_swap(req, schedules, employees, rules)
        k = key[req.request_id]
        expected_failed = [k["expected_failed_check"]] if k["expected_failed_check"] else []
        ok = res.decision == k["expected_decision"] and res.failed == expected_failed
        (right if ok else wrong).append((req.request_id, res, k))
    return {"right": right, "wrong": wrong}


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the rule engine against the planted answer keys.")
    ap.add_argument("--data", default=str(d.DEFAULT_DATA_DIR))
    ap.add_argument("--show-findings", action="store_true", help="print every finding")
    args = ap.parse_args()
    data_dir = Path(args.data)

    ts = score_timesheets(data_dir)
    by_type = lambda s: Counter(k[0] for k in s)
    planted, found, missed, extra = (by_type(ts[x]) for x in ("planted", "found", "missed", "extra"))

    print("Timesheet errors (rule engine vs answer key)")
    print(f"  {'error type':22} {'planted':>8} {'found':>6} {'missed':>7} {'extra':>6}")
    for t in ERROR_TYPES:
        print(f"  {t:22} {planted[t]:>8} {found[t]:>6} {missed[t]:>7} {extra[t]:>6}")
    print(f"  {'TOTAL':22} {len(ts['planted']):>8} {len(ts['found']):>6} "
          f"{len(ts['missed']):>7} {len(ts['extra']):>6}")

    sw = score_swaps(data_dir)
    print(f"\nSwap requests: {len(sw['right'])} of {len(sw['right']) + len(sw['wrong'])} decisions match the answer key")
    for rid, res, k in sw["wrong"]:
        print(f"  {rid}: engine said {res.decision} {res.failed}, key says {k['expected_decision']} {k['expected_failed_check']}")

    if args.show_findings:
        print("\nAll findings:")
        for f in ts["findings"]:
            print(f"  {f.error_type:20} {f.employee_id} {f.date}  {f.detail}")


if __name__ == "__main__":
    main()

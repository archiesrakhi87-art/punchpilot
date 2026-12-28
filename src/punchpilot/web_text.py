"""Plain-words text for the web app (phase 7), kept free of Streamlit so it can be tested.

All data is synthetic.
"""
from __future__ import annotations

from typing import Any


def _yes_no(value: Any, yes: str, no: str) -> str:
    return yes if value else no


def _hours(value: Any) -> str:
    try:
        return f"{float(value):g} h"
    except (TypeError, ValueError):
        return str(value)


def describe_checks(checks: dict[str, Any] | None) -> str:
    """The server's checks on a proposed change, as one plain sentence.

    The server returns these checks as a small dict (for example
    {'clears_error': True, 'problems_before': 1, 'problems_after': 0}).
    Known keys get plain words; any other key is still shown, so nothing is hidden.
    """
    if not checks:
        return "Server checks: none recorded."
    checks = dict(checks)
    parts: list[str] = []

    if "clears_error" in checks:
        parts.append(_yes_no(checks.pop("clears_error"), "the fix clears the error",
                             "the fix does not clear the error"))
    if "problems_before" in checks or "problems_after" in checks:
        before, after = checks.pop("problems_before", "?"), checks.pop("problems_after", "?")
        parts.append(f"problems on that day go from {before} to {after}")
    if "overtime_owed_hours" in checks:
        parts.append(f"overtime owed {_hours(checks.pop('overtime_owed_hours'))}")
    if "unpaid_before" in checks or "unpaid_after" in checks:
        before, after = checks.pop("unpaid_before", "?"), checks.pop("unpaid_after", "?")
        parts.append(f"unpaid overtime goes from {_hours(before)} to {_hours(after)}")
    if "rule_engine_recommendation" in checks:
        parts.append(f"the rule engine says {checks.pop('rule_engine_recommendation')}")
    if "matches_rule_engine" in checks:
        parts.append(_yes_no(checks.pop("matches_rule_engine"), "the agent's decision matches it",
                             "the agent's decision does not match it"))
    if "failed_checks" in checks:
        failed = checks.pop("failed_checks") or []
        parts.append("failed checks: " + ", ".join(str(f) for f in failed) if failed
                     else "every swap check passed")
    if "needs_linked_approval" in checks:
        parts.append(_yes_no(checks.pop("needs_linked_approval"),
                             "it rests on other changes that need approval first",
                             "it rests on no other changes"))
    if "linked_changes" in checks:
        linked = checks.pop("linked_changes") or []
        if linked:
            parts.append("linked changes: " + ", ".join(
                f"{x.get('change_id')} ({x.get('status')})" for x in linked))
    checks.pop("reply_sha256", None)  # a fingerprint of the reply text, not useful to a reader

    for key, value in checks.items():
        parts.append(f"{key.replace('_', ' ')}: {value}")

    if not parts:
        return "Server checks: none recorded."
    text = "; ".join(parts)
    return f"Server checks: {text[0].upper()}{text[1:]}."


def empty_summary_note(guard_events: list[dict] | None) -> str:
    """What to show when the report's summary is empty, so the line never reads as broken."""
    removed = [e for e in (guard_events or []) if e.get("guard") == "output" and e.get("action") == "removed"]
    if removed:
        return ("_(empty: the output guard removed what the agent drafted here. "
                "The reason is under \"Guardrails that fired\" below.)_")
    return "_(the agent wrote no summary)_"


def recorded_queue_rows(recordings: list[dict]) -> list[dict[str, Any]]:
    """The changes that recorded runs put in front of a manager, with what the manager decided.

    Each row names the recording it comes from, so the page can show it as a recording
    and never as the visitor's own queue.
    """
    rows: list[dict[str, Any]] = []
    for rec in recordings:
        paused = rec.get("paused") or {}
        pending = paused.get("pending") or []
        if not pending:
            continue
        final = rec.get("final") or {}
        decided = {d.get("change_id"): d for d in final.get("decisions") or []}
        notes = (rec.get("manager_answer") or {}).get("notes") or {}
        for item in pending:
            cid = item.get("change_id")
            d = decided.get(cid, {})
            rows.append({
                "recording": rec.get("title", ""),
                "recorded on": str(rec.get("recorded_at", ""))[:10],
                "change": cid,
                "kind": item.get("kind"),
                "target": item.get("target_id"),
                "error": item.get("error_type") or "",
                "status": d.get("status", "pending"),
                "decided by": d.get("decided_by") or "",
                "note": notes.get(cid, ""),
            })
    return rows

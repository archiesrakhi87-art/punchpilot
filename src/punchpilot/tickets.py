"""Jira tickets about timesheets and shifts, and how PunchPilot checks them (phase 5).

A ticket is a support request such as "I forgot to clock out on Nov 4". The
facts the check needs come from the ticket's *labels*, not from its text:

    emp-E010            who the ticket is about (the requester)
    site-L1             their site
    week-2026-11-02     the pay week, by its Monday
    date-2026-11-04     the day, for day-level problems (optional)
    type-missed-punch   what kind of problem it reports
    req-R001            the swap request, for type-swap-request

Labels are plain Jira fields any project has, so the demo site needs no
custom fields. The free text is only shown to the guard and, quoted as data,
to the model that words the reply. It never decides who or when: a ticket
whose text names another employee still only checks the employee in its label.

The check itself is plain Python over the wfm-mcp read tools (called over
MCP, like the agent does), and ends in one of four verdicts:

    confirmed          the rule engine found the reported problem (swaps: the check ran)
    not_found          the data shows no problem for that person and week
    different_problem  the data shows another problem than the one reported
    needs_person       out of scope, missing or wrong fields, or the guard flagged the text

For a confirmed problem with a data fix (missed punch, unpaid overtime, double
punch) the checker also drafts the fix, in the same shape as the agent's
propose_correction calls. Nothing is queued or written here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Verdict = Literal["confirmed", "not_found", "different_problem", "needs_person"]

# Ticket type (label "type-..." with dashes) -> the rule engine's error types it covers.
TICKET_TYPES: dict[str, tuple[str, ...]] = {
    "missed_punch": ("missed_punch",),
    "overtime_not_paid": ("unpaid_overtime",),
    "meal_or_rest": ("missed_meal_break", "short_rest"),
    "hours_over_limit": ("over_weekly_limit",),
    "double_punch": ("overlapping_punches",),
    "swap_request": (),
    "other": (),
}
DAY_LEVEL_ERRORS = ("missed_punch", "overlapping_punches", "missed_meal_break", "short_rest")
WEEKLY_ERRORS = ("unpaid_overtime", "over_weekly_limit")

ERROR_WORDS = {
    "missed_punch": "a missing punch",
    "overlapping_punches": "clock-ins at two sites at the same time",
    "unpaid_overtime": "overtime that was paid as regular hours",
    "missed_meal_break": "a meal break that was missed or too short",
    "short_rest": "less than the required rest between two shifts",
    "over_weekly_limit": "more hours than the weekly limit",
}
TYPE_WORDS = {
    "missed_punch": "a missing punch",
    "overtime_not_paid": "unpaid overtime",
    "meal_or_rest": "a meal break or rest problem",
    "hours_over_limit": "hours over the weekly limit",
    "double_punch": "a double punch",
    "swap_request": "a shift swap",
    "other": "something outside timesheets and shifts",
}

EMP_RE = re.compile(r"^E\d{3}$")
SITE_RE = re.compile(r"^L\d+$")
REQ_RE = re.compile(r"^R\d{3}$")


# ---------------------------------------------------------------- the ticket

class Ticket(BaseModel):
    """One Jira ticket as PunchPilot reads it. Text fields are untrusted."""
    key: str
    summary: str = ""
    description: str = ""
    status: str = ""
    labels: list[str] = Field(default_factory=list)
    created: str | None = None


@dataclass
class TicketFields:
    employee_id: str | None = None
    site: str | None = None
    week: date | None = None
    day: date | None = None
    request_id: str | None = None
    ticket_type: str | None = None
    ref: str | None = None
    problems: list[str] = field(default_factory=list)  # what is missing or wrong, in plain words


def _date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def parse_fields(labels: list[str]) -> TicketFields:
    """Read the structured fields from a ticket's labels. Anything odd becomes a problem, never a guess."""
    f = TicketFields()
    seen: dict[str, list[str]] = {}
    for label in labels:
        prefix, _, value = label.partition("-")
        if value:
            seen.setdefault(prefix.lower(), []).append(value)
    for prefix, values in seen.items():
        if len(values) > 1 and prefix in ("emp", "site", "week", "date", "type", "req"):
            f.problems.append(f"the ticket has more than one {prefix} label")
    one = {k: v[0] for k, v in seen.items() if len(v) == 1}

    if "emp" in one:
        if EMP_RE.match(one["emp"]):
            f.employee_id = one["emp"]
        else:
            f.problems.append("the employee label is not an id like E010")
    elif "emp" not in seen:
        f.problems.append("the ticket has no employee id (a label like emp-E010)")
    if "site" in one:
        if SITE_RE.match(one["site"]):
            f.site = one["site"]
        else:
            f.problems.append("the site label is not a site like L1")
    elif "site" not in seen:
        f.problems.append("the ticket has no site (a label like site-L1)")
    if "week" in one:
        w = _date(one["week"])
        if w is None or w.weekday() != 0:
            f.problems.append("the week label is not a Monday date like 2026-11-02")
        else:
            f.week = w
    elif "week" not in seen:
        f.problems.append("the ticket has no pay week (a label like week-2026-11-02)")
    if "date" in one:
        dd = _date(one["date"])
        if dd is None:
            f.problems.append("the date label is not a date like 2026-11-04")
        elif f.week and not f.week <= dd <= f.week + timedelta(days=6):
            f.problems.append("the date is not in the ticket's pay week")
        else:
            f.day = dd
    if "type" in one:
        t = one["type"].replace("-", "_")
        if t in TICKET_TYPES:
            f.ticket_type = t
        else:
            f.problems.append("the ticket type label is not one PunchPilot knows")
    elif "type" not in seen:
        f.problems.append("the ticket has no type (a label like type-missed-punch)")
    if "req" in one:
        if REQ_RE.match(one["req"]):
            f.request_id = one["req"]
        else:
            f.problems.append("the swap request label is not an id like R001")
    if f.ticket_type == "swap_request" and f.request_id is None and "req" not in seen:
        f.problems.append("a swap ticket needs the swap request id (a label like req-R001)")
    if "ref" in one:
        f.ref = one["ref"]
    return f


# ---------------------------------------------------------------- the result

class TicketFix(BaseModel):
    """A drafted propose_correction call (or propose_swap_decision for swaps)."""
    tool: Literal["propose_correction", "propose_swap_decision"]
    args: dict[str, Any]


class TicketCheck(BaseModel):
    """What the checker found for one ticket. Graph code turns it into pending changes."""
    ticket_key: str
    verdict: Verdict
    ticket_type: str | None = None
    employee_id: str | None = None
    site: str | None = None
    week: str | None = None
    day: str | None = None
    why: str = Field(description="One plain sentence for the manager")
    matched: list[dict] = Field(default_factory=list)       # findings that match the report
    other_findings: list[dict] = Field(default_factory=list)
    swap: dict | None = None
    fixes: list[TicketFix] = Field(default_factory=list)
    reply: str = ""                                          # the template reply for the employee
    resolution: Literal["resolve", "leave_open"] = "leave_open"
    add_labels: list[str] = Field(default_factory=list)
    flagged: str | None = None                               # the guard's reason, if it flagged the text
    facts: dict[str, Any] = Field(default_factory=dict)      # every value the reply may use


class ToolCaller(Protocol):
    """Anything with McpToolbox's call(): the real toolbox, or a stub in tests."""

    async def call(self, name: str, args: dict[str, Any]) -> Any: ...


# ---------------------------------------------------------------- the checker

def _when(row: dict) -> str:
    """Weekly errors are dated by their Monday, so they read as a week, not a day."""
    return f"in the week of {row['date']}" if row["error_type"] in WEEKLY_ERRORS else f"on {row['date']}"


def _finding_row(row: dict) -> dict:
    return {k: row[k] for k in ("error_type", "employee_id", "date", "detail", "evidence_punch_ids")}


class TicketChecker:
    """Checks one ticket against the data through the wfm-mcp read tools."""

    def __init__(self, tools: ToolCaller):
        self.tools = tools

    async def _read(self, name: str, args: dict) -> tuple[dict | None, str]:
        outcome = await self.tools.call(name, args)
        return (outcome.data, "") if outcome.ok else (None, outcome.text)

    def _needs_person(self, ticket: Ticket, f: TicketFields, why: str, reply: str, **extra) -> TicketCheck:
        return TicketCheck(
            ticket_key=ticket.key, verdict="needs_person", ticket_type=f.ticket_type,
            employee_id=f.employee_id, site=f.site, week=f.week.isoformat() if f.week else None,
            day=f.day.isoformat() if f.day else None, why=why, reply=reply, resolution="leave_open",
            add_labels=["needs-human", "punchpilot-checked"], **extra)

    async def check(self, ticket: Ticket, flagged: str | None = None) -> TicketCheck:
        f = parse_fields(ticket.labels)
        if flagged:
            # The text tried to give instructions. Nothing in it is acted on, and nothing is posted:
            # a person reads the ticket.
            return self._needs_person(ticket, f, f"The guard flagged the ticket text ({flagged}).", "",
                                      flagged=flagged)
        if f.problems:
            missing = "; ".join(f.problems)
            return self._needs_person(
                ticket, f, f"The ticket's fields can't be used: {missing}.",
                f"Thanks for the ticket. Before it can be checked, it needs a few details: {missing}. "
                "A person from the workforce team will follow up.")
        if f.ticket_type == "other":
            return self._needs_person(
                ticket, f, "The ticket is about something outside timesheets and shifts.",
                "Thanks for the ticket. This isn't something the timesheet check covers, so a person from "
                "the workforce team will pick it up.")

        sheet, err = await self._read("get_timesheet", {"employee_id": f.employee_id, "period": f.week.isoformat()})
        if sheet is None:
            return self._needs_person(
                ticket, f, f"The timesheet could not be read: {err[:200]}",
                "Thanks for the ticket. The employee id or pay week on it doesn't match the timesheet "
                "records, so a person from the workforce team will check it.")
        home = sheet["employee"]["home_location_id"]
        if home != f.site:
            return self._needs_person(
                ticket, f, f"The ticket says site {f.site}, but {f.employee_id} works at {home}.",
                "Thanks for the ticket. The site on it doesn't match the employee's site, so a person "
                "from the workforce team will check it.")

        if f.ticket_type == "swap_request":
            return await self._check_swap(ticket, f)
        return await self._check_error(ticket, f, sheet)

    # ---------- swaps ----------

    async def _check_swap(self, ticket: Ticket, f: TicketFields) -> TicketCheck:
        swap, err = await self._read("check_swap", {"request_id": f.request_id})
        if swap is None:
            return self._needs_person(ticket, f, f"The swap request could not be read: {err[:200]}",
                                      "Thanks for the ticket. The swap request id on it wasn't found, so a "
                                      "person from the workforce team will check it.")
        if swap["requester_id"] != f.employee_id:
            return self._needs_person(
                ticket, f, f"Swap {f.request_id} was asked for by {swap['requester_id']}, not {f.employee_id}.",
                "Thanks for the ticket. The swap request on it belongs to someone else, so a person from "
                "the workforce team will check it.")
        decision = swap["recommendation"]
        failed = [c["check"] for c in swap["checks"] if not c["passed"]]
        shift = swap["shift"]
        facts = {"request_id": f.request_id, "shift_id": shift["shift_id"], "shift_date": str(shift["date"]),
                 "taker_id": swap["taker_id"], "decision": decision, "failed_checks": failed}
        if decision == "approve":
            reply = (f"Thanks for the ticket. A manager has approved swap request {f.request_id}: "
                     f"{swap['taker_id']} takes shift {shift['shift_id']} on {shift['date']}, because every "
                     "swap check passed.")
            reason = (f"every swap check passes for {swap['taker_id']} taking {shift['shift_id']}: "
                      "free, skilled, within the weekly limit and enough rest")
        else:
            reply = (f"Thanks for the ticket. A manager has declined swap request {f.request_id} for shift "
                     f"{shift['shift_id']} on {shift['date']}, because it fails these checks: "
                     f"{', '.join(failed).replace('_', ' ')}.")
            reason = f"the swap fails these rule checks: {', '.join(failed)}"
        return TicketCheck(
            ticket_key=ticket.key, verdict="confirmed", ticket_type=f.ticket_type, employee_id=f.employee_id,
            site=f.site, week=f.week.isoformat(), why=f"Swap {f.request_id}: the rule engine says {decision}.",
            swap=facts, reply=reply, resolution="resolve", add_labels=["punchpilot-checked"],
            fixes=[TicketFix(tool="propose_swap_decision",
                             args={"request_id": f.request_id, "decision": decision, "reason": reason})],
            facts=facts)

    # ---------- timesheet errors ----------

    async def _check_error(self, ticket: Ticket, f: TicketFields, sheet: dict) -> TicketCheck:
        listed, err = await self._read("list_exceptions", {"location_id": f.site, "period": f.week.isoformat()})
        if listed is None:
            return self._needs_person(ticket, f, f"The exceptions could not be read: {err[:200]}",
                                      "Thanks for the ticket. The check could not run just now, so a person "
                                      "from the workforce team will look at it.")
        mine = [_finding_row(r) for r in listed["exceptions"] if r["employee_id"] == f.employee_id]
        wanted = TICKET_TYPES[f.ticket_type]

        def on_day(r: dict) -> bool:
            # Weekly errors are dated by their Monday, so a day only narrows day-level errors.
            return f.day is None or r["error_type"] in WEEKLY_ERRORS or str(r["date"]) == f.day.isoformat()

        matched = [r for r in mine if r["error_type"] in wanted and on_day(r)]
        others = [r for r in mine if r not in matched]
        base = dict(ticket_key=ticket.key, ticket_type=f.ticket_type, employee_id=f.employee_id, site=f.site,
                    week=f.week.isoformat(), day=f.day.isoformat() if f.day else None)
        when = f"on {f.day.isoformat()}" if f.day else f"in the week of {f.week.isoformat()}"

        if not matched and not others:
            reply = (f"Thanks for the ticket. The timesheet for {f.employee_id} {when} shows no "
                     f"{TYPE_WORDS[f.ticket_type].removeprefix('a ')}: the punches and pay match the site's rules. "
                     "If something still looks wrong, reply here and a person will check it with you.")
            return TicketCheck(**base, verdict="not_found", why=f"No problem found for {f.employee_id} {when}.",
                               reply=reply, resolution="resolve", add_labels=["punchpilot-checked"],
                               facts={"employee_id": f.employee_id, "when": when})
        if not matched:
            first = others[0]
            reply = (f"Thanks for the ticket. The timesheet for {f.employee_id} {when} doesn't show "
                     f"{TYPE_WORDS[f.ticket_type]}, but it does show {ERROR_WORDS[first['error_type']]} "
                     f"{_when(first)} (punches {', '.join(first['evidence_punch_ids'][:6])}). "
                     "The ticket stays open, and a manager will look at that with you.")
            return TicketCheck(**base, verdict="different_problem", other_findings=others,
                               why=(f"{f.employee_id} reported {TYPE_WORDS[f.ticket_type]}, but the data shows "
                                    f"{', '.join(sorted({r['error_type'] for r in others}))}."),
                               reply=reply, resolution="leave_open", add_labels=["needs-human", "punchpilot-checked"],
                               facts={"employee_id": f.employee_id, "when": when, "other": first})

        fixes, fix_words = self._fixes(matched, sheet)
        first = matched[0]
        punch_ids = ", ".join(first["evidence_punch_ids"][:6])
        if fixes:
            reply = (f"Thanks for reporting this. The timesheet for {f.employee_id} shows "
                     f"{ERROR_WORDS[first['error_type']]} {_when(first)} (punches {punch_ids}). "
                     f"A manager has approved the fix: {fix_words}.")
            resolution, labels = "resolve", ["punchpilot-checked"]
        else:
            reply = (f"Thanks for reporting this. The timesheet for {f.employee_id} shows "
                     f"{ERROR_WORDS[first['error_type']]} {_when(first)} (punches {punch_ids}). "
                     "This isn't a data mistake to correct, so the ticket stays open and a manager will follow "
                     "up with you.")
            resolution, labels = "leave_open", ["needs-human", "punchpilot-checked"]
        return TicketCheck(**base, verdict="confirmed", matched=matched, other_findings=others, fixes=fixes,
                           why=f"The rule engine found {', '.join(r['error_type'] for r in matched)} for "
                               f"{f.employee_id} {when}.",
                           reply=reply, resolution=resolution, add_labels=labels,
                           facts={"employee_id": f.employee_id, "matched": matched, "fix": fix_words})

    @staticmethod
    def _fixes(matched: list[dict], sheet: dict) -> tuple[list[TicketFix], str]:
        """Draft a fix for the first fixable finding, from the timesheet the tool returned."""
        days = {str(dd["date"]): dd for dd in sheet["days"]}
        for r in matched:
            et = r["error_type"]
            if et == "unpaid_overtime":
                owed = sheet["week_totals"]["overtime_hours_owed"]
                paid = (sheet.get("paid") or {}).get("overtime_hours", 0)
                hours = round(owed - paid, 2)
                if hours <= 0 or not r["evidence_punch_ids"]:
                    continue
                return [TicketFix(tool="propose_correction", args={
                    "punch_id": r["evidence_punch_ids"][0], "error_type": et, "action": "pay_overtime",
                    "hours": hours,
                    "reason": f"{hours:.2f} overtime hours owed that week were paid as regular hours"})], \
                    f"pay {hours:.2f} hours as overtime"
            day = days.get(str(r["date"]))
            if not day or not day["punches"] or not day["scheduled"]:
                continue
            shift = day["scheduled"][0]
            types = [p["punch_type"] for p in day["punches"] if p["location_id"] == shift["location_id"]]
            if et == "missed_punch":
                missing = "OUT" if "OUT" not in types else "IN" if "IN" not in types else None
                if missing is None:
                    continue
                at = (shift["end"] if missing == "OUT" else shift["start"])[11:16]
                word = "clock-out" if missing == "OUT" else "clock-in"
                return [TicketFix(tool="propose_correction", args={
                    "punch_id": day["punches"][0]["punch_id"], "error_type": et, "action": "add_punch",
                    "punch_type": missing, "time": at,
                    "reason": f"the {missing} punch is missing; add it at the planned shift {'end' if missing == 'OUT' else 'start'} {at}"})], \
                    f"add the missing {word} at {at}, the planned shift {'end' if missing == 'OUT' else 'start'}"
            if et == "overlapping_punches":
                stray = next((p for p in day["punches"] if p["location_id"] != shift["location_id"]), None)
                if stray is None:
                    continue
                return [TicketFix(tool="propose_correction", args={
                    "punch_id": stray["punch_id"], "error_type": et, "action": "remove_site_punches",
                    "reason": f"punches at {stray['location_id']} overlap the planned shift at {shift['location_id']}"})], \
                    f"remove the punches at {stray['location_id']}, which overlap the planned shift at {shift['location_id']}"
        return [], ""


# ---------------------------------------------------------------- the reply check

NUMBER_RE = re.compile(r"\d+(?:[.:]\d+)*")
ID_RE = re.compile(r"\b[EPSRC]\d{3,5}\b")


def facts_text(check: TicketCheck) -> str:
    """Everything a reply may mention, as one string: the template reply and the facts."""
    return check.reply + " " + json.dumps(check.facts, default=str) + " " + json.dumps(check.matched + check.other_findings, default=str)


def reply_problems(reply: str, check: TicketCheck, masker=None) -> list[str]:
    """Why a model-written reply can't be posted, or [] if it may go to the manager.

    Every id and number in it must come from the check's facts; it must name no other employee,
    hold no personal data and no instruction-like text, and stay short.
    """
    from .guardrails import find_injection  # local: guardrails is heavier than this module needs

    problems = []
    if not reply.strip():
        return ["the reply is empty"]
    if len(reply) > 1200:
        problems.append("the reply is too long")
    allowed = facts_text(check)
    ids = set(ID_RE.findall(reply)) - set(ID_RE.findall(allowed))
    if ids:
        problems.append(f"ids not in the facts: {', '.join(sorted(ids))}")
    numbers = set(NUMBER_RE.findall(reply)) - set(NUMBER_RE.findall(allowed))
    numbers = {n for n in numbers if not ID_RE.search(n)}
    if numbers:
        problems.append(f"numbers not in the facts: {', '.join(sorted(numbers))}")
    if masker is not None and masker.mask_text(reply) != reply:
        problems.append("personal data")
    if find_injection(reply):
        problems.append("instruction-like text")
    return problems

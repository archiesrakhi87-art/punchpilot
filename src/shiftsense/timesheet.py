"""Turn raw punches into work days.

A punch is one tap on the clock: IN, MEAL_START, MEAL_END or OUT.
A session is one IN ... OUT block at one location.
A work day is everything one person punched on one shift date.

While building sessions we note any punch that is missing (for example an
IN with no OUT). Those notes become "missed punch" errors later.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .data import Punch


@dataclass
class Session:
    location_id: str
    start: datetime
    end: datetime
    meals: list[tuple[datetime, datetime]] = field(default_factory=list)


@dataclass
class WorkDay:
    employee_id: str
    date: date
    sessions: list[Session] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # missing-punch notes

    @property
    def complete(self) -> bool:
        """True when every punch has its partner, so hours can be trusted."""
        return not self.problems and bool(self.sessions)

    @property
    def first_in(self) -> datetime:
        return min(s.start for s in self.sessions)

    @property
    def last_out(self) -> datetime:
        return max(s.end for s in self.sessions)

    @property
    def meals(self) -> list[tuple[datetime, datetime]]:
        return sorted(m for s in self.sessions for m in s.meals)

    def worked_minutes(self) -> int:
        """Minutes worked: time clocked in (overlaps counted once) minus meals."""
        intervals = sorted((s.start, s.end) for s in self.sessions)
        merged: list[list[datetime]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)  # overlapping: join them
            else:
                merged.append([start, end])
        clocked = sum((end - start for start, end in merged), timedelta())
        meals = sum((end - start for start, end in self.meals), timedelta())
        return int((clocked - meals).total_seconds() // 60)


def _read_sequence(punches: list[Punch], day: WorkDay) -> None:
    """Walk one person's punches at one location in time order.

    We expect: IN, then any number of MEAL_START/MEAL_END pairs, then OUT.
    Anything else is written to day.problems.
    """
    open_in: datetime | None = None
    open_meal: datetime | None = None
    meals: list[tuple[datetime, datetime]] = []
    loc = punches[0].location_id

    for p in punches:
        t = p.punch_type
        if t == "IN":
            if open_in is not None:
                day.problems.append(f"IN at {p.timestamp:%H:%M} while already clocked in (no OUT)")
            open_in, open_meal, meals = p.timestamp, None, []
        elif t == "MEAL_START":
            if open_in is None:
                day.problems.append(f"MEAL_START at {p.timestamp:%H:%M} with no IN")
            elif open_meal is not None:
                day.problems.append(f"MEAL_START at {p.timestamp:%H:%M} with no MEAL_END before it")
            open_meal = p.timestamp
        elif t == "MEAL_END":
            if open_meal is None:
                day.problems.append(f"MEAL_END at {p.timestamp:%H:%M} with no MEAL_START")
            else:
                meals.append((open_meal, p.timestamp))
                open_meal = None
        elif t == "OUT":
            if open_in is None:
                day.problems.append(f"OUT at {p.timestamp:%H:%M} with no IN")
            else:
                if open_meal is not None:
                    day.problems.append(f"OUT at {p.timestamp:%H:%M} during an open meal (no MEAL_END)")
                day.sessions.append(Session(loc, open_in, p.timestamp, meals))
            open_in, open_meal, meals = None, None, []
        else:
            day.problems.append(f"unknown punch type {t!r}")

    if open_in is not None:
        day.problems.append(f"IN at {open_in:%H:%M} has no OUT")


def build_workdays(punches: list[Punch]) -> dict[tuple[str, date], WorkDay]:
    """Group punches into {(employee_id, shift_date): WorkDay}."""
    groups: dict[tuple[str, date, str], list[Punch]] = defaultdict(list)
    for p in punches:
        groups[(p.employee_id, p.shift_date, p.location_id)].append(p)

    days: dict[tuple[str, date], WorkDay] = {}
    for (emp, d, _loc), group in sorted(groups.items()):
        day = days.setdefault((emp, d), WorkDay(emp, d))
        group.sort(key=lambda p: p.timestamp)
        _read_sequence(group, day)
    return days


def week_start(d: date) -> date:
    """Weeks run Monday to Sunday."""
    return d - timedelta(days=d.weekday())

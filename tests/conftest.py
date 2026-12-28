"""Shared test helpers."""
import os

# The CLIs read a .env file; tests must never pick up real values from one.
os.environ["PUNCHPILOT_NO_DOTENV"] = "1"
# Agent runs save traces; keep the ones tests make out of the repo.
import tempfile
os.environ["PUNCHPILOT_TRACE_DIR"] = tempfile.mkdtemp(prefix="punchpilot-traces-")
from datetime import date, datetime

import pytest

from punchpilot.data import Employee, Punch
from punchpilot.generate import generate
from punchpilot.rules import load_rules


@pytest.fixture(scope="session")
def rules():
    return load_rules()


@pytest.fixture(scope="session")
def generated_dir(tmp_path_factory):
    """A fresh data set made with the default seed in a temp folder."""
    out = tmp_path_factory.mktemp("data")
    generate(out, seed=42)
    return out


def emp(employee_id="E1", limit=48, loc="L1", skills=("cashier",)):
    return Employee(employee_id, "Test Person", loc, "cashier", tuple(skills), "full_time", limit)


def punches(employee_id, day, *items, loc="L1"):
    """punches("E1", "2026-11-02", ("IN", "06:00"), ("OUT", "14:30"))"""
    d = date.fromisoformat(day)
    return [
        Punch(f"P{i}", employee_id, item[2] if len(item) > 2 else loc, d, item[0],
              datetime.fromisoformat(f"{day}T{item[1]}"))
        for i, item in enumerate(items)
    ]


def clean_day(employee_id="E1", day="2026-11-02", start="06:00", end="14:30"):
    """8 hours worked with a 30-minute meal at 10:00."""
    return punches(employee_id, day, ("IN", start), ("MEAL_START", "10:00"),
                   ("MEAL_END", "10:30"), ("OUT", end))

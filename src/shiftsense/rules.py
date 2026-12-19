"""Load the pay rules from config/pay_rules.yaml into simple Python objects."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# The repo root is two folders above this file: src/shiftsense/rules.py
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "pay_rules.yaml"


@dataclass(frozen=True)
class PayRules:
    """The rule set for one site. All limits are stored in minutes."""

    daily_overtime_after_min: int
    weekly_overtime_after_min: int
    meal_required_if_worked_more_than_min: int
    meal_min_minutes: int
    meal_must_start_within_min: int
    min_rest_min: int


def _to_rules(block: dict) -> PayRules:
    meal = block["meal_break"]
    return PayRules(
        daily_overtime_after_min=int(block["daily_overtime_after_hours"] * 60),
        weekly_overtime_after_min=int(block["weekly_overtime_after_hours"] * 60),
        meal_required_if_worked_more_than_min=int(meal["required_if_worked_more_than_hours"] * 60),
        meal_min_minutes=int(meal["min_minutes"]),
        meal_must_start_within_min=int(meal["must_start_within_hours"] * 60),
        min_rest_min=int(block["min_rest_between_shifts_hours"] * 60),
    )


def load_rules(path: str | Path = DEFAULT_RULES_PATH) -> dict[str, PayRules]:
    """Return {location_id: PayRules} for every site in the YAML file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {loc_id: _to_rules(block) for loc_id, block in raw["locations"].items()}

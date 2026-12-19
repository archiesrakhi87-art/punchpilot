"""Mask personal data before anything leaves the MCP server.

The tools only ever put employee ids (E001, E002, ...) in their answers, so
names, emails and phone numbers should never appear. This module is the
safety net behind that: every tool answer passes through Masker.mask, which

  1. replaces any known employee name or email with that person's id, and
  2. replaces anything that still looks like an email or a phone number
     with a fixed placeholder.

This is simple rule-based masking for phase 2. The plan adds Microsoft
Presidio in phase 4 (guardrails) for free text such as notes.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A number that starts with + (like "+91 0036913810"), or 10 or more digits in a
# row. Dates such as 2026-11-03 and ids such as P00001 do not match.
PHONE_RE = re.compile(r"\+\d[\d\s-]{7,}\d|\b\d{10,}\b")

EMAIL_TOKEN = "[email]"
PHONE_TOKEN = "[phone]"


@dataclass(frozen=True)
class Masker:
    # (text to find, what to put instead), longest first so "Anvi Konda"
    # is replaced before any shorter value could match inside it.
    replacements: tuple[tuple[str, str], ...]

    @classmethod
    def from_employees_csv(cls, path: str | Path) -> "Masker":
        pairs: list[tuple[str, str]] = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                emp_id = row["employee_id"]
                for col in ("name", "email"):
                    value = (row.get(col) or "").strip()
                    if value:
                        pairs.append((value, emp_id))
        pairs.sort(key=lambda p: len(p[0]), reverse=True)
        return cls(tuple(pairs))

    def mask_text(self, text: str) -> str:
        for value, token in self.replacements:
            if value.lower() in text.lower():
                text = re.sub(re.escape(value), token, text, flags=re.IGNORECASE)
        text = EMAIL_RE.sub(EMAIL_TOKEN, text)
        text = PHONE_RE.sub(PHONE_TOKEN, text)
        return text

    def mask(self, value: Any) -> Any:
        """Mask every string inside dicts, lists and tuples. Other values pass through."""
        if isinstance(value, str):
            return self.mask_text(value)
        if isinstance(value, dict):
            return {k: self.mask(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.mask(v) for v in value]
        return value

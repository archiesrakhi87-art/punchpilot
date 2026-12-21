"""Mask personal data before anything leaves the MCP server.

The tools only ever put employee ids (E001, E002, ...) in their answers, so
names, emails and phone numbers should never appear. This module is the
safety net behind that: every tool answer passes through Masker.mask, which

  1. replaces any known employee name or email with that person's id, and
  2. replaces anything that still looks like an email or a phone number
     with a fixed placeholder.

Phase 4 adds mask_request for what a person types: on top of the above it
replaces a lone first or last name from the roster with "[name]" (a lone name
can belong to more than one person, so it gets no id).

The build plan suggested Microsoft Presidio here. It needs a large spaCy
language model to find names in free text; this data has a known roster, so
matching against it is exact and has no download. Presidio is a later option
if free text from real systems ever comes in.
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
NAME_TOKEN = "[name]"


@dataclass(frozen=True)
class Masker:
    # (text to find, what to put instead), longest first so "Anvi Konda"
    # is replaced before any shorter value could match inside it.
    replacements: tuple[tuple[str, str], ...]
    # Single first and last names from the roster, for mask_request.
    name_parts: frozenset[str] = frozenset()

    @classmethod
    def from_employees_csv(cls, path: str | Path) -> "Masker":
        pairs: list[tuple[str, str]] = []
        parts: set[str] = set()
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                emp_id = row["employee_id"]
                for col in ("name", "email"):
                    value = (row.get(col) or "").strip()
                    if value:
                        pairs.append((value, emp_id))
                parts.update(w for w in (row.get("name") or "").split() if len(w) >= 3)
        pairs.sort(key=lambda p: len(p[0]), reverse=True)
        return cls(tuple(pairs), frozenset(parts))

    def mask_text(self, text: str) -> str:
        for value, token in self.replacements:
            if value.lower() in text.lower():
                text = re.sub(re.escape(value), token, text, flags=re.IGNORECASE)
        text = EMAIL_RE.sub(EMAIL_TOKEN, text)
        text = PHONE_RE.sub(PHONE_TOKEN, text)
        return text

    def mask_request(self, text: str) -> str:
        """mask_text, plus lone roster first or last names (capitalised, whole words) become [name]."""
        text = self.mask_text(text)
        if self.name_parts:
            text = re.sub(r"\b[A-Z][a-z]{2,}\b",
                          lambda m: NAME_TOKEN if m.group(0) in self.name_parts else m.group(0), text)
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

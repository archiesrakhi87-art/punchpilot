"""Read the project's .env file into the environment, so no extra tool is needed to run the CLIs.

Only lines like NAME=value are read. A name that is already set in the environment is
left as it is, so a value set in the shell always wins. Values are never printed or logged.
Set PUNCHPILOT_NO_DOTENV=1 to skip this (the tests do).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from .rules import REPO_ROOT

SKIP_ENV = "PUNCHPILOT_NO_DOTENV"
_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")


def parse_env(text: str) -> dict[str, str]:
    """NAME=value lines to a dict. Comments, blank lines and anything else are ignored."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        name = name.strip()
        if not sep or not _NAME_RE.match(name):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()  # an inline comment after a space
        out[name] = value
    return out


def find_env_file(start: Path | None = None) -> Path | None:
    """The .env in the current folder, else the one at the project root."""
    for folder in (start or Path.cwd(), REPO_ROOT):
        p = folder / ".env"
        if p.is_file():
            return p
    return None


def load_env_file(path: Path | None = None, *, start: Path | None = None) -> list[str]:
    """Set the names in .env that the environment doesn't have yet. Returns those names only."""
    if os.environ.get(SKIP_ENV) == "1":
        return []
    path = path or find_env_file(start)
    if path is None:
        for folder in (start or Path.cwd(), REPO_ROOT):
            if (folder / ".env.txt").is_file():
                print(f"Note: found {folder / '.env.txt'}; rename it to .env so PunchPilot can read it.",
                      file=sys.stderr)
                break
        return []
    try:
        values = parse_env(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError):
        print(f"Note: could not read {path}.", file=sys.stderr)
        return []
    loaded = []
    for name, value in values.items():
        if name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded

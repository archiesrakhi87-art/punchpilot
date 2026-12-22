"""No secrets in the repo: no API keys or private keys in any tracked file, and .env is ignored."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS = {
    "Groq API key": r"gsk_[A-Za-z0-9]{20,}",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "Anthropic key": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "AWS access key": r"AKIA[0-9A-Z]{16}",
    "GitHub token": r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "Slack token": r"xox[abposr]-[A-Za-z0-9-]{10,}",
    "private key": r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "Atlassian API token": r"ATATT[A-Za-z0-9_=-]{20,}",
    "JWT": r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.",
}


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [ROOT / f for f in out.splitlines() if f]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


@pytest.mark.parametrize("name, pattern", SECRET_PATTERNS.items())
def test_no_secret_in_any_tracked_file(name, pattern):
    rx = re.compile(pattern)
    found = []
    for path in tracked_files():
        if not path.is_file() or path.suffix in {".db", ".xlsx", ".png"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if rx.search(text):
            found.append(str(path.relative_to(ROOT)))
    assert not found, f"{name} found in: {found}"


def test_env_files_are_ignored():
    rules = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in rules and ".env.*" in rules
    example = (ROOT / ".env.example").read_text()
    assert all(line.split("=", 1)[1].split("#")[0].strip() == ""
               for line in example.splitlines() if "=" in line and not line.startswith("#"))

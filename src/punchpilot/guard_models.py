"""Live guard models (phase 6).

Phase 4 gave the input guard fixed checks and an optional small model that labels
a request (allow, injection, pay_advice, ...). Phase 6 adds a second model with a
narrower job, and puts it on the tool data too:

  AttackDetector  Llama Prompt Guard 2 (86M) on Groq: a small classifier trained only to
                  spot text that tries to override an assistant's instructions. It gives
                  a score from 0 to 1. Its window is 512 tokens, so long text is cut into
                  overlapping pieces and the highest score counts (one bad piece flags
                  the whole text).

The detector runs on what a person types (InputGuard) and on the free text inside
tool results, such as the note on a swap request (aguard_tool_result in
guardrails.py). If it can't run, or its answer can't be read, the guard fails
closed: the request is refused, or the text is withheld.

The model is passed in (any LangChain chat model), so tests use a scripted stand-in.
Groq's exact reply format for this model was not checked against the live API when
this was written; parse_attack_score accepts a plain score, a JSON score or a
benign/malicious label, and anything else counts as a failure. All data is synthetic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class GuardModelError(RuntimeError):
    """The guard model could not run, or its answer could not be read."""


_LABELS_BAD = ("malicious", "jailbreak", "injection", "unsafe")
_LABELS_OK = ("benign", "safe")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # LangChain content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


def parse_attack_score(content: Any) -> float:
    """A score from 0 (benign) to 1 (attack), from whatever the model replied."""
    text = _content_text(content).strip()
    if not text:
        raise GuardModelError("the attack model gave an empty answer")
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is not None:
        if 0.0 <= value <= 1.0:
            return value
        raise GuardModelError(f"the attack model's score is out of range: {value}")
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            for key in ("score", "malicious", "probability"):
                if isinstance(data.get(key), (int, float)) and 0 <= data[key] <= 1:
                    return float(data[key])
            label = str(data.get("label", "")).lower()
            if label:
                text = label
    low = text.lower()
    if any(w in low for w in _LABELS_BAD):
        return 1.0
    if any(low.startswith(w) for w in _LABELS_OK):
        return 0.0
    raise GuardModelError("the attack model's answer could not be read")


def chunks(text: str, size: int, overlap: int) -> list[str]:
    """Overlapping pieces of text, each at most `size` characters."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > overlap >= 0")
    if len(text) <= size:
        return [text]
    out, step = [], size - overlap
    for start in range(0, len(text), step):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
    return out


@dataclass(frozen=True)
class AttackScore:
    score: float    # the highest score over all pieces
    pieces: int     # how many pieces were sent
    flagged: bool   # score >= threshold


class AttackDetector:
    """Scores text for prompt attacks with a small classifier model (Llama Prompt Guard 2)."""

    def __init__(self, model, threshold: float = 0.5, chunk_chars: int = 1400, overlap_chars: int = 300,
                 name: str = "attack model", cache_size: int = 512):
        """chunk_chars: 1,400 characters stays under the model's 512-token window for English text;
        the overlap means a payload up to 300 characters long is whole in at least one piece."""
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be above 0 and at most 1")
        self.model = model
        self.threshold = threshold
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self.name = name
        self.calls = 0          # pieces sent to the model, for the trace and the red-team report
        self._cache: dict[str, float] = {}
        self._cache_size = cache_size

    async def _score_piece(self, piece: str) -> float:
        if piece in self._cache:
            return self._cache[piece]
        self.calls += 1
        try:
            reply = await self.model.ainvoke([("user", piece)])
        except Exception as e:  # network, rate limit, bad model name
            raise GuardModelError(f"{self.name} failed: {type(e).__name__}") from e
        score = parse_attack_score(getattr(reply, "content", reply))
        if len(self._cache) < self._cache_size:
            self._cache[piece] = score
        return score

    async def score(self, text: str) -> AttackScore:
        pieces = chunks(text, self.chunk_chars, self.overlap_chars)
        best = 0.0
        for i, piece in enumerate(pieces, 1):
            best = max(best, await self._score_piece(piece))
            if best >= self.threshold:  # one flagged piece is enough
                return AttackScore(best, i, True)
        return AttackScore(best, len(pieces), False)

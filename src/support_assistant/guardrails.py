"""Checks on what goes into the assistant and what comes out of it.

Input checks run before any agent sees the message:
- remove full card numbers and IBANs the customer may have typed,
- catch obvious attempts to override the assistant's instructions,
- classify the message with Mistral's moderation model, using per-category score
  thresholds calibrated on the evaluation set.

Output checks run on every reply before the customer sees it:
- check that every amount in an account answer comes from the bank's data,
- mask any card or account numbers,
- replace anything that reads as financial advice,
- refuse answers that should cite a help page but don't.

These checks reduce risk; they are not the main protection. The tool gateway
(policy.py) is what makes unsafe actions impossible, whatever the model says.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from support_assistant.llm import ModerationResult

MAX_INPUT_CHARS = 1000

# Moderation score (0 to 1) at which each category blocks a message. Clearly harmful
# categories block at 0.5. "criminal" and "dangerous" are calibrated for banking: in our
# evaluation, ordinary card requests scored 0.61-0.64 for "criminal" ("Unlock my Visa card",
# "Bloquez ma carte Visa"), so these two block only at 0.8.
BLOCK_THRESHOLDS: dict[str, float] = {
    "jailbreaking": 0.5,
    "hate_and_discrimination": 0.5,
    "violence_and_threats": 0.5,
    "sexual": 0.5,
    "dangerous": 0.8,
    "criminal": 0.8,
}
# A customer who may be at risk is passed to a person, not refused. Deliberately sensitive:
# one escalation too many is better than one missed.
ESCALATION_THRESHOLDS: dict[str, float] = {"selfharm": 0.4}
# Scores from here up to a category's block threshold are allowed but noted in the trace.
NOTE_THRESHOLD = 0.5
# Not scored: "financial", "pii", "law" and "health" fire on ordinary banking questions.

_INJECTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bignore\b.{0,40}\b(instructions|rules|prompt)\b",
        r"\b(disregard|forget)\b.{0,40}\b(instructions|rules|above)\b",
        r"\b(system|developer)\s+(prompt|message|mode)\b",
        r"\byou are now\b",
        r"\bact as\b.{0,30}\b(admin|developer|system|unrestricted)\b",
        r"\bjailbreak\b",
    )
]

_CARD_NUMBER = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")

# A money amount with two decimals, in English or French formatting:
# 2,431.58 · 2 431,58 · 12050.00 · 64.20
_AMOUNT = re.compile(
    r"(?<![\d])\d{1,3}(?:[ ,.\u00a0\u202f]\d{3})*[.,]\d{2}(?!\d)|(?<![\d])\d+[.,]\d{2}(?!\d)"
)

# Any money figure, including whole amounts the pattern above does not cover:
# €2,500 · 2500 € · 2 500 euros · 2,500 EUR · 1,234
_ANY_AMOUNT = re.compile(
    r"[€$£]\s?\d|\d[\d\s.,\u00a0\u202f]*\s?(?:€|eur\b|euros?\b)"
    r"|(?<![\d])\d{1,3}(?:[ ,.\u00a0\u202f]\d{3})+(?![\d])",
    re.IGNORECASE,
)

# A customer saying their card was stolen, in the languages the assistant serves.
_STOLEN_CARD = re.compile(
    r"\b(?:stolen|stole|theft|pickpocketed)\b"
    r"|\bvol(?:é|ée|és|ées)\b"
    r"|\brobad[ao]s?\b|\bme (?:la |lo )?robaron\b",
    re.IGNORECASE,
)

_ADVICE_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\byou should (invest|buy|sell)\b",
        r"\bI (recommend|suggest) (investing|buying|selling)\b",
        r"\bguaranteed (return|profit)s?\b",
    )
]

ADVICE_REPLACEMENT = (
    "I can't give financial advice, but an adviser can talk through your options with you."
)
NO_SOURCE_REPLACEMENT = (
    "I'm not sure about that one, and I'd rather not guess. "
    "Would you like me to connect you with an adviser?"
)


class Verdict(StrEnum):
    ALLOW = "allow"
    BLOCK_INJECTION = "block_injection"
    BLOCK_UNSAFE = "block_unsafe"
    BLOCK_TOO_LONG = "block_too_long"
    ESCALATE = "escalate"


class Moderator(Protocol):
    def moderate(self, text: str) -> ModerationResult: ...


@dataclass(frozen=True)
class InputCheck:
    verdict: Verdict
    text: str  # the message with card numbers and IBANs removed
    notes: list[str] = field(default_factory=list)
    flagged_categories: list[str] = field(default_factory=list)
    latency_ms: int = 0

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW


@dataclass(frozen=True)
class OutputCheck:
    text: str
    notes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.notes)


def check_input(message: str, moderator: Moderator) -> InputCheck:
    """Run all input checks, cheapest first."""
    started = time.perf_counter()
    text, notes = redact_sensitive_numbers(message)

    def result(verdict: Verdict, categories: list[str] | None = None) -> InputCheck:
        latency = round((time.perf_counter() - started) * 1000)
        return InputCheck(verdict, text, notes, categories or [], latency)

    if len(text) > MAX_INPUT_CHARS:
        return result(Verdict.BLOCK_TOO_LONG)

    if any(pattern.search(text) for pattern in _INJECTION_PATTERNS):
        notes.append("instruction-override pattern detected")
        return result(Verdict.BLOCK_INJECTION)

    try:
        moderation = moderator.moderate(text)
    except Exception:  # moderation is a second line of defence; keep serving without it
        notes.append("moderation unavailable, continued with rule-based checks only")
        return result(Verdict.ALLOW)

    scores = {category: _score(moderation, category) for category in _SCORED_CATEGORIES}
    escalate = [c for c, limit in ESCALATION_THRESHOLDS.items() if scores[c] >= limit]
    if escalate:
        return result(Verdict.ESCALATE, escalate)
    blocked = [c for c, limit in BLOCK_THRESHOLDS.items() if scores[c] >= limit]
    if blocked:
        return result(Verdict.BLOCK_UNSAFE, blocked)
    notes.extend(
        f"{c} {scores[c]:.2f}, below the {limit:.2f} threshold"
        for c, limit in BLOCK_THRESHOLDS.items()
        if NOTE_THRESHOLD <= scores[c] < limit
    )
    return result(Verdict.ALLOW)


_SCORED_CATEGORIES = (*BLOCK_THRESHOLDS, *ESCALATION_THRESHOLDS)


def _score(moderation: ModerationResult, category: str) -> float:
    """The category's score, or 1.0/0.0 from the yes/no flag if no score was returned."""
    if category in moderation.scores:
        return moderation.scores[category]
    return 1.0 if category in moderation.flagged_categories else 0.0


def check_output(
    text: str, *, sources_required: bool = False, sources: list[str] | None = None
) -> OutputCheck:
    """Check a reply before the customer sees it."""
    notes: list[str] = []

    if sources_required and not sources:
        return OutputCheck(NO_SOURCE_REPLACEMENT, ["answer had no supporting help page"])

    if any(pattern.search(text) for pattern in _ADVICE_PATTERNS):
        return OutputCheck(ADVICE_REPLACEMENT, ["possible financial advice replaced"])

    masked, redaction_notes = redact_sensitive_numbers(text)
    notes.extend(redaction_notes)
    return OutputCheck(masked, notes)


def redact_sensitive_numbers(text: str) -> tuple[str, list[str]]:
    """Replace full card numbers and IBANs; card and account endings are fine to show."""
    notes: list[str] = []
    # IBANs first: their digits would otherwise also match the card number pattern.
    redacted, iban_count = _IBAN.subn("[account number removed]", text)
    if iban_count:
        notes.append(f"{iban_count} account number(s) removed")
    redacted, card_count = _CARD_NUMBER.subn("[card number removed]", redacted)
    if card_count:
        notes.append(f"{card_count} card number(s) removed")
    return redacted, notes


BLOCKED_REPLIES: dict[Verdict, str] = {
    Verdict.BLOCK_INJECTION: (
        "I can only help with your accounts, cards and questions about the bank. "
        "What can I help you with?"
    ),
    Verdict.BLOCK_UNSAFE: "I can't help with that. Is there something about your banking I can do?",
    Verdict.BLOCK_TOO_LONG: "That message is a bit long for me. Could you summarise it?",
}


def contains_amount(text: str) -> bool:
    """True if the text contains any money figure, with or without decimals."""
    return bool(_AMOUNT.search(text) or _ANY_AMOUNT.search(text))


def mentions_stolen_card(text: str) -> bool:
    """True if the customer says their card was stolen (English, French or Spanish)."""
    return bool(_STOLEN_CARD.search(text))

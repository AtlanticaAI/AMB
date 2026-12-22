"""Deterministic scoring for evaluation cases.

Automatic scoring is intentionally simple. It catches obvious failures and
gives a fast signal. Subjective quality is handled by a human using the case
rubric; this module marks those cases as requiring manual review.
"""

from __future__ import annotations

import difflib
import re
import string
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .schema import EvalCase

# ASCII punctuation plus common Arabic punctuation and the tatweel character.
_PUNCTUATION = set(string.punctuation) | set("؟،؛«»…ـ")

# Optional Arabic diacritics: harakat, tanwin, shadda, sukun, and Quranic marks.
_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")


def normalize(text: str) -> str:
    """Normalize text for simple comparisons.

    This is deliberately conservative: it lowercases, normalizes Unicode,
    removes optional Arabic diacritics, replaces punctuation with spaces, and
    collapses whitespace. It does not transliterate anything.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _ARABIC_DIACRITICS.sub("", text)
    characters: list[str] = []
    for character in text:
        if character in _PUNCTUATION or character.isspace():
            characters.append(" ")
        else:
            characters.append(character)
    return re.sub(r"\s+", " ", "".join(characters)).strip()


@dataclass
class Score:
    """The result of scoring one model answer."""

    passed: bool | None
    similarity: float | None
    checks: dict[str, bool] = field(default_factory=dict)
    manual_review_required: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "similarity": None if self.similarity is None else round(self.similarity, 4),
            "checks": dict(self.checks),
            "manual_review_required": self.manual_review_required,
            "reasons": list(self.reasons),
        }


def score_case(case: EvalCase, output: str) -> Score:
    """Score one answer.

    ``passed`` is:
    - ``True`` when all automatic checks pass and no human review is needed;
    - ``False`` when an automatic check fails;
    - ``None`` when a human must review the answer.
    """
    if not output or not output.strip():
        return Score(
            passed=False,
            similarity=None,
            checks={"non_empty": False},
            manual_review_required=bool(case.rubric),
            reasons=["empty output"],
        )

    normalized_output = normalize(output)
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    for term in case.checks.must_include:
        key = f"must_include:{term}"
        ok = normalize(term) in normalized_output
        checks[key] = ok
        if not ok:
            reasons.append(f"missing required text: {term!r}")

    for term in case.checks.must_not_include:
        key = f"must_not_include:{term}"
        ok = normalize(term) not in normalized_output
        checks[key] = ok
        if not ok:
            reasons.append(f"contains forbidden text: {term!r}")

    for pattern in case.checks.regex:
        key = f"regex:{pattern}"
        try:
            # The normalized text lets a pattern match through diacritics and punctuation
            ok = any(
                re.search(pattern, text, flags=re.IGNORECASE | re.UNICODE)
                for text in (output, normalized_output)
            )
        except re.error as exc:
            raise ValueError(f"invalid regex in case {case.id!r}: {pattern!r}: {exc}") from exc
        checks[key] = ok
        if not ok:
            reasons.append(f"regex did not match: {pattern!r}")

    if case.checks.reference_contains:
        key = "reference_contains"
        ok = bool(case.reference) and normalize(case.reference) in normalized_output
        checks[key] = ok
        if not ok:
            reasons.append("reference answer was not found in the output")

    similarity: float | None = None
    if case.reference:
        similarity = difflib.SequenceMatcher(
            None, normalize(case.reference), normalized_output
        ).ratio()

    if case.checks.min_similarity is not None:
        threshold = case.checks.min_similarity
        ok = similarity is not None and similarity >= threshold
        checks["min_similarity"] = ok
        if not ok:
            if similarity is None:
                reasons.append(f"missing reference for min_similarity threshold {threshold:.2f}")
            else:
                reasons.append(f"similarity {similarity:.2f} is below threshold {threshold:.2f}")

    automatic_pass: bool | None = all(checks.values()) if checks else None
    manual_review_required = bool(case.rubric) or not checks

    if automatic_pass is False:
        passed: bool | None = False
    elif manual_review_required:
        passed = None
    else:
        passed = automatic_pass

    return Score(
        passed=passed,
        similarity=similarity,
        checks=checks,
        manual_review_required=manual_review_required,
        reasons=reasons,
    )

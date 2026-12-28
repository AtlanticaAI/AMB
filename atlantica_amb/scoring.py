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


_TIFINAGH_RE = re.compile(r"[\u2D30-\u2D7F]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")

_TAMAZIGHT_CHAR_FOLD = str.maketrans({
    "ɣ": "g",  # handled after digraphs, but safe fallback
    "ɛ": "3",
    "ʕ": "3",
    "ḥ": "h",
    "7": "h",
    "š": "c",
    "č": "c",
    "ž": "j",
    "ǧ": "j",
    "ğ": "j",
    "ṭ": "t",
    "ṯ": "t",
    "ḍ": "d",
    "ḏ": "d",
    "ṣ": "s",
    "ẓ": "z",
    "ṛ": "r",
    "ʷ": "w",
    "o": "u",
    "9": "q",
    "5": "x",
    # Moroccan Arabic-script Tamazight spelling variants
    "گ": "ك",
    "ڭ": "ك",
    "ڨ": "ك",
    "ݣ": "ك",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ى": "ي",
    "ة": "ت",
})


def has_script(text: str, script: str) -> bool:
    """Return True if text contains alphabetic characters from the requested script."""
    target = script.strip().lower()
    if target == "tifinagh":
        return bool(_TIFINAGH_RE.search(text))
    if target == "arabic":
        return bool(_ARABIC_LETTER_RE.search(text))
    if target == "latin":
        return bool(_LATIN_LETTER_RE.search(text))
    raise ValueError(f"unsupported script: {script!r}")


def normalize_tamazight(text: str) -> str:
    """Orthography-tolerant normalization for Moroccan Tamazight (Latin, Arabic, Tifinagh).

    Folds everyday Moroccan chat / academic spelling differences (e.g. ``ɣ``/``gh``,
    ``š``/``sh``/``ch``/``c``, ``kh``/``x``, ``ḥ``/``7``/``h``, ``ɛ``/``3``, emphatic dots,
    ``گ``/``ڭ``/``ك``, and doubled consonants) so authentic spelling variants match
    deterministically without false negatives.
    """
    base = normalize(text)
    base = base.replace("gh", "ɣ").replace("kh", "x").replace("sh", "c").replace("ch", "c")
    base = base.translate(_TAMAZIGHT_CHAR_FOLD)
    # Collapse doubled non-space characters (gemination variants such as taddart / tadart)
    base = re.sub(r"([^\s])\1+", r"\1", base)
    return base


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
    tolerant = case.checks.tamazight_tolerant
    tolerant_output = normalize_tamazight(output) if tolerant else ""
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    for script_name in case.checks.require_scripts:
        key = f"require_script:{script_name}"
        ok = has_script(output, script_name)
        checks[key] = ok
        if not ok:
            reasons.append(f"missing required script: {script_name!r}")

    for script_name in case.checks.forbid_scripts:
        key = f"forbid_script:{script_name}"
        ok = not has_script(output, script_name)
        checks[key] = ok
        if not ok:
            reasons.append(f"contains forbidden script: {script_name!r}")

    for term in case.checks.must_include:
        key = f"must_include:{term}"
        ok = normalize(term) in normalized_output or (
            tolerant and normalize_tamazight(term) in tolerant_output
        )
        checks[key] = ok
        if not ok:
            reasons.append(f"missing required text: {term!r}")

    for term in case.checks.must_not_include:
        key = f"must_not_include:{term}"
        ok = normalize(term) not in normalized_output and not (
            tolerant and normalize_tamazight(term) in tolerant_output
        )
        checks[key] = ok
        if not ok:
            reasons.append(f"contains forbidden text: {term!r}")

    for pattern in case.checks.regex:
        key = f"regex:{pattern}"
        try:
            # The normalized text lets a pattern match through diacritics and punctuation
            candidates = (output, normalized_output, tolerant_output) if tolerant else (output, normalized_output)
            ok = any(
                re.search(pattern, text, flags=re.IGNORECASE | re.UNICODE)
                for text in candidates
                if text
            )
        except re.error as exc:
            raise ValueError(f"invalid regex in case {case.id!r}: {pattern!r}: {exc}") from exc
        checks[key] = ok
        if not ok:
            reasons.append(f"regex did not match: {pattern!r}")

    if case.checks.reference_contains:
        key = "reference_contains"
        ok = bool(case.reference) and (
            normalize(case.reference) in normalized_output
            or (tolerant and normalize_tamazight(case.reference) in tolerant_output)
        )
        checks[key] = ok
        if not ok:
            reasons.append("reference answer was not found in the output")

    similarity: float | None = None
    if case.reference:
        similarity = difflib.SequenceMatcher(
            None, normalize(case.reference), normalized_output
        ).ratio()
        if tolerant:
            tol_sim = difflib.SequenceMatcher(
                None, normalize_tamazight(case.reference), tolerant_output
            ).ratio()
            similarity = max(similarity, tol_sim)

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

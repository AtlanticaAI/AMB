"""Data model for Atlantica Moroccan Benchmark (AMB) cases.

A case is one prompt plus the information needed to score the answer. Cases are
stored as JSONL (one JSON object per line), which is easy to review, diff, and
append to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
import re
from typing import Any


class ValidationError(ValueError):
    """Raised when an evaluation case is malformed."""


class Task(str, Enum):
    TRANSLATION = "translation"
    GENERATION = "generation"
    REWRITING = "rewriting"
    TRANSLITERATION = "transliteration"
    UNDERSTANDING = "understanding"
    CULTURE = "culture"
    HISTORY = "history"
    GEOGRAPHY = "geography"
    REGIONAL = "regional"
    PRACTICAL = "practical"
    SAFETY = "safety"
    INSTRUCTION = "instruction"


class Language(str, Enum):
    DARIJA = "darija"
    TAMAZIGHT = "tamazight"
    MSA = "msa"
    MIXED = "mixed"
    FRENCH = "french"
    ENGLISH = "english"


class Script(str, Enum):
    ARABIC = "arabic"
    LATIN = "latin"
    TIFINAGH = "tifinagh"
    MIXED = "mixed"
    NONE = "none"


class Split(str, Enum):
    DEV = "dev"
    HIDDEN = "hidden"


class Variety(str, Enum):
    NATIONAL = "national"
    CASABLANCA = "casablanca"
    RABAT = "rabat"
    MARRAKECH = "marrakech"
    FES = "fes"
    TANGIER = "tangier"
    RIF = "rif"
    SOUSS = "souss"
    SAHARA = "sahara"
    DIASPORA = "diaspora"
    TACHELHIT = "tachelhit"
    TARIFIT = "tarifit"
    CENTRAL_ATLAS = "central_atlas"
    STANDARD_AMAZIGH = "standard_amazigh"
    UNKNOWN = "unknown"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class SourceType(str, Enum):
    HUMAN = "human"
    OPEN_DATASET = "open_dataset"
    GEMINI_ASSISTED = "gemini_assisted"
    AI_ASSISTED = "ai_assisted"


class ReviewStatus(str, Enum):
    DRAFT = "draft"
    AI_REVIEWED = "ai_reviewed"  # checked by an AI model, not by a person
    REVIEWED = "reviewed"


def _as_str_list(value: Any, field_name: str, case_id: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationError(f"case {case_id!r}: {field_name} must be a list")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValidationError(
                f"case {case_id!r}: every item in {field_name} must be a non-empty string"
            )
        result.append(item)
    return result


def _optional_str(value: Any, field_name: str, case_id: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"case {case_id!r}: {field_name} must be a non-empty string or null"
        )
    return value


_CHECKABLE_SCRIPTS = frozenset({"tifinagh", "latin", "arabic"})


def _as_script_list(value: Any, field_name: str, case_id: str) -> list[str]:
    items = _as_str_list(value, field_name, case_id)
    cleaned: list[str] = []
    for item in items:
        s = item.strip().lower()
        if s not in _CHECKABLE_SCRIPTS:
            allowed = ", ".join(sorted(_CHECKABLE_SCRIPTS))
            raise ValidationError(
                f"case {case_id!r}: {field_name} entries must be one of: {allowed}"
            )
        if s not in cleaned:
            cleaned.append(s)
    return cleaned


@dataclass
class Checks:
    """Automatic, deterministic checks applied to a model answer."""

    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    regex: list[str] = field(default_factory=list)
    reference_contains: bool = False
    min_similarity: float | None = None
    require_scripts: list[str] = field(default_factory=list)
    forbid_scripts: list[str] = field(default_factory=list)
    tamazight_tolerant: bool = False

    @classmethod
    def from_dict(cls, raw: Any, case_id: str = "<unknown>") -> "Checks":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValidationError(f"case {case_id!r}: checks must be an object")

        min_similarity = raw.get("min_similarity")
        if min_similarity is not None:
            if isinstance(min_similarity, bool) or not isinstance(
                min_similarity, (int, float)
            ):
                raise ValidationError(
                    f"case {case_id!r}: checks.min_similarity must be a number"
                )
            if not 0 <= min_similarity <= 1:
                raise ValidationError(
                    f"case {case_id!r}: checks.min_similarity must be between 0 and 1"
                )
            min_similarity = float(min_similarity)

        reference_contains = raw.get("reference_contains", False)
        if not isinstance(reference_contains, bool):
            raise ValidationError(
                f"case {case_id!r}: checks.reference_contains must be a boolean"
            )

        tamazight_tolerant = raw.get("tamazight_tolerant", False)
        if not isinstance(tamazight_tolerant, bool):
            raise ValidationError(
                f"case {case_id!r}: checks.tamazight_tolerant must be a boolean"
            )

        require_scripts = _as_script_list(
            raw.get("require_scripts"), "checks.require_scripts", case_id
        )
        forbid_scripts = _as_script_list(
            raw.get("forbid_scripts"), "checks.forbid_scripts", case_id
        )
        overlap = set(require_scripts) & set(forbid_scripts)
        if overlap:
            raise ValidationError(
                f"case {case_id!r}: scripts cannot be both required and forbidden: {sorted(overlap)}"
            )

        return cls(
            must_include=_as_str_list(
                raw.get("must_include"), "checks.must_include", case_id
            ),
            must_not_include=_as_str_list(
                raw.get("must_not_include"), "checks.must_not_include", case_id
            ),
            regex=_as_str_list(raw.get("regex"), "checks.regex", case_id),
            reference_contains=reference_contains,
            min_similarity=min_similarity,
            require_scripts=require_scripts,
            forbid_scripts=forbid_scripts,
            tamazight_tolerant=tamazight_tolerant,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "must_include": list(self.must_include),
            "must_not_include": list(self.must_not_include),
            "regex": list(self.regex),
            "reference_contains": self.reference_contains,
            "min_similarity": self.min_similarity,
        }
        if self.require_scripts:
            out["require_scripts"] = list(self.require_scripts)
        if self.forbid_scripts:
            out["forbid_scripts"] = list(self.forbid_scripts)
        if self.tamazight_tolerant:
            out["tamazight_tolerant"] = True
        return out

    def has_automatic_check(self) -> bool:
        return bool(
            self.must_include
            or self.must_not_include
            or self.regex
            or self.reference_contains
            or self.min_similarity is not None
            or self.require_scripts
            or self.forbid_scripts
        )


@dataclass
class EvalCase:
    """One benchmark prompt and its scoring information."""

    id: str
    task: Task
    language: Language
    script: Script
    prompt: str
    system: str | None = None
    reference: str | None = None
    rubric: list[str] = field(default_factory=list)
    checks: Checks = field(default_factory=Checks)
    metadata: dict[str, Any] = field(default_factory=dict)
    split: Split = Split.DEV
    weight: float = 1.0
    variety: Variety = Variety.UNKNOWN
    region: str | None = None
    tags: list[str] = field(default_factory=list)
    difficulty: Difficulty = Difficulty.MEDIUM
    source_type: SourceType = SourceType.HUMAN
    review_status: ReviewStatus = ReviewStatus.DRAFT
    reviewer: str | None = None
    reviewed_at: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvalCase":
        if not isinstance(raw, dict):
            raise ValidationError("each case must be a JSON object")

        case_id = raw.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValidationError("id must be a non-empty string")

        metadata = raw.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValidationError(f"case {case_id!r}: metadata must be an object")

        def top_or_meta(key: str, default: Any = None) -> Any:
            value = raw.get(key)
            if value is None:
                value = metadata.get(key, default)
            return value

        def enum_from_value(enum_cls: type[Enum], key: str, value: Any) -> Any:
            if value is None:
                raise ValidationError(f"case {case_id!r}: missing required field {key!r}")
            try:
                return enum_cls(value)
            except ValueError:
                allowed = ", ".join(str(item.value) for item in enum_cls)
                raise ValidationError(
                    f"case {case_id!r}: {key} must be one of: {allowed}"
                ) from None

        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValidationError(f"case {case_id!r}: prompt must be a non-empty string")

        system = raw.get("system")
        if system is not None and not isinstance(system, str):
            raise ValidationError(f"case {case_id!r}: system must be a string or null")

        reference = raw.get("reference")
        if reference is not None:
            if not isinstance(reference, str) or not reference.strip():
                raise ValidationError(
                    f"case {case_id!r}: reference must be a non-empty string or null"
                )

        weight = raw.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValidationError(f"case {case_id!r}: weight must be a number")
        if weight <= 0:
            raise ValidationError(f"case {case_id!r}: weight must be greater than 0")

        return cls(
            id=case_id,
            task=enum_from_value(Task, "task", raw.get("task")),
            language=enum_from_value(Language, "language", raw.get("language")),
            script=enum_from_value(Script, "script", raw.get("script", "none")),
            prompt=prompt,
            system=system,
            reference=reference,
            rubric=_as_str_list(raw.get("rubric"), "rubric", case_id),
            checks=Checks.from_dict(raw.get("checks"), case_id),
            metadata=metadata,
            split=enum_from_value(Split, "split", raw.get("split", "dev")),
            weight=float(weight),
            variety=enum_from_value(
                Variety, "variety", top_or_meta("variety", "unknown")
            ),
            region=_optional_str(top_or_meta("region"), "region", case_id),
            tags=_as_str_list(top_or_meta("tags"), "tags", case_id),
            difficulty=enum_from_value(
                Difficulty, "difficulty", top_or_meta("difficulty", "medium")
            ),
            source_type=enum_from_value(
                SourceType, "source_type", top_or_meta("source_type", "human")
            ),
            review_status=enum_from_value(
                ReviewStatus,
                "review_status",
                top_or_meta("review_status", "draft"),
            ),
            reviewer=_optional_str(top_or_meta("reviewer"), "reviewer", case_id),
            reviewed_at=_optional_str(
                top_or_meta("reviewed_at"), "reviewed_at", case_id
            ),
        )

    def validate(self) -> None:
        """Check invariants that cannot be enforced by the constructor alone."""
        if not self.id.strip():
            raise ValidationError("id must be a non-empty string")
        if not self.prompt.strip():
            raise ValidationError(f"case {self.id!r}: prompt must be non-empty")
        if self.weight <= 0:
            raise ValidationError(f"case {self.id!r}: weight must be greater than 0")
        if self.checks.min_similarity is not None and not self.reference:
            raise ValidationError(
                f"case {self.id!r}: min_similarity requires a reference answer"
            )
        if self.checks.reference_contains and not self.reference:
            raise ValidationError(
                f"case {self.id!r}: reference_contains requires a reference answer"
            )
        if not (self.reference or self.rubric or self.checks.has_automatic_check()):
            raise ValidationError(
                f"case {self.id!r}: add a reference, a rubric, or at least one check"
            )
        for pattern in self.checks.regex:
            try:
                re.compile(pattern, flags=re.IGNORECASE | re.UNICODE)
            except re.error as exc:
                raise ValidationError(
                    f"case {self.id!r}: invalid regex {pattern!r}: {exc}"
                ) from exc
        for criterion in self.rubric:
            if not criterion.strip():
                raise ValidationError(
                    f"case {self.id!r}: rubric criteria must be non-empty"
                )
        if self.region is not None and not self.region.strip():
            raise ValidationError(f"case {self.id!r}: region must be non-empty")
        if self.review_status != ReviewStatus.DRAFT:
            if not self.reviewer:
                raise ValidationError(
                    f"case {self.id!r}: reviewed cases require a reviewer"
                )
            if not self.reviewed_at:
                raise ValidationError(
                    f"case {self.id!r}: reviewed cases require reviewed_at"
                )
            try:
                date.fromisoformat(self.reviewed_at)
            except ValueError:
                raise ValidationError(
                    f"case {self.id!r}: reviewed_at must be an ISO date (YYYY-MM-DD)"
                ) from None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task.value,
            "language": self.language.value,
            "script": self.script.value,
            "variety": self.variety.value,
            "region": self.region,
            "tags": list(self.tags),
            "difficulty": self.difficulty.value,
            "source_type": self.source_type.value,
            "review_status": self.review_status.value,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "prompt": self.prompt,
            "system": self.system,
            "reference": self.reference,
            "rubric": list(self.rubric),
            "checks": self.checks.to_dict(),
            "metadata": dict(self.metadata),
            "split": self.split.value,
            "weight": self.weight,
        }

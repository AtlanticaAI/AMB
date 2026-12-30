"""Load, validate, and filter Atlantica evaluation datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from .schema import EvalCase, ValidationError


class DatasetError(ValueError):
    """Raised when a dataset file cannot be loaded."""


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load a JSONL dataset and fail loudly on the first bad row."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")
    if not path.is_file():
        raise DatasetError(f"dataset is not a file: {path}")

    cases: list[EvalCase] = []
    seen: dict[str, int] = {}

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise DatasetError(f"{path}:{line_number}: each line must be a JSON object")
            try:
                case = EvalCase.from_dict(raw)
                case.validate()
            except ValidationError as exc:
                raise DatasetError(f"{path}:{line_number}: {exc}") from exc
            if case.id in seen:
                raise DatasetError(
                    f"{path}:{line_number}: duplicate id {case.id!r} "
                    f"(first seen on line {seen[case.id]})"
                )
            seen[case.id] = line_number
            cases.append(case)

    if not cases:
        raise DatasetError(f"{path}: no cases found")
    return cases


def check_manifest(path: str | Path) -> str | None:
    """Compare a dataset with a matching ``*MANIFEST.json`` next to it.

    Checks ``MANIFEST.json`` first, then any sibling ``*MANIFEST.json`` file
    whose ``cases_file`` matches ``path.name``. Returns the manifest version,
    or None when no manifest describes this file.
    """
    path = Path(path)
    candidates: list[Path] = []
    default_manifest = path.parent / "MANIFEST.json"
    if default_manifest.exists():
        candidates.append(default_manifest)
    for candidate in sorted(path.parent.glob("*MANIFEST.json")):
        if candidate != default_manifest:
            candidates.append(candidate)

    for manifest_path in candidates:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{manifest_path}: invalid JSON: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("cases_file") != path.name:
            continue
        if manifest.get("sha256") != dataset_sha256(path):
            raise DatasetError(f"{path}: sha256 does not match {manifest_path}")
        return str(manifest.get("version", "unknown"))
    return None


def filter_cases(
    cases: Iterable[EvalCase],
    *,
    split: str | None = None,
    task: str | None = None,
    language: str | None = None,
    limit: int | None = None,
) -> list[EvalCase]:
    """Return cases matching the filters, preserving file order."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than 0")

    selected: list[EvalCase] = []
    for case in cases:
        if split is not None and case.split.value != split:
            continue
        if task is not None and case.task.value != task:
            continue
        if language is not None and case.language.value != language:
            continue
        selected.append(case)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def dataset_sha256(path: str | Path) -> str:
    """Hash the dataset so a run can be tied to exact input data."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()

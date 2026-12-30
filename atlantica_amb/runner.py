"""Run evaluation cases against a provider and save reproducible results."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .dataset import dataset_sha256, load_cases
from .providers import Provider
from .schema import EvalCase
from .scoring import score_case


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunResult:
    case_id: str
    task: str
    language: str
    variety: str
    region: str | None
    tags: list[str]
    difficulty: str
    source_type: str
    review_status: str
    split: str
    provider: str
    model: str
    output: str | None
    latency_ms: float
    error: str | None
    score: dict[str, Any] | None
    usage: dict[str, Any] | None
    cost_usd: float | None
    timestamp: str
    script: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task": self.task,
            "language": self.language,
            "variety": self.variety,
            "script": self.script,
            "region": self.region,
            "tags": list(self.tags),
            "difficulty": self.difficulty,
            "source_type": self.source_type,
            "review_status": self.review_status,
            "split": self.split,
            "provider": self.provider,
            "model": self.model,
            "output": self.output,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            "score": self.score,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "timestamp": self.timestamp,
        }


def _load_rows(results_path: Path) -> dict[str, dict[str, Any]]:
    """Read earlier results, dropping a last line cut short by an interrupted run."""
    text = results_path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if line_number == len(lines):
                break
            raise ValueError(f"{results_path}:{line_number}: invalid JSON: {exc}") from exc
        if isinstance(row, dict) and isinstance(row.get("case_id"), str):
            rows[row["case_id"]] = row
    if text and not text.endswith("\n"):
        # New rows are appended, so the file has to end with a complete line
        _write_rows(results_path, rows)
    return rows


def _write_rows(results_path: Path, rows: dict[str, dict[str, Any]]) -> None:
    partial = results_path.with_suffix(".jsonl.tmp")
    with partial.open("w", encoding="utf-8") as handle:
        for row in rows.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(results_path)


ProgressCallback = Callable[[int, int, dict[str, Any]], None]


def _status(row: dict[str, Any]) -> str:
    if row.get("error"):
        return "error"
    score = row.get("score") or {}
    if score.get("passed") is True:
        return "pass"
    if score.get("passed") is False:
        return "fail"
    return "manual"


def _auto_check_outcome(row: dict[str, Any]) -> bool | None:
    """Return True if automatic checks passed, False if failed, None if not auto-checked."""
    if row.get("error"):
        return None
    score = row.get("score") or {}
    checks = score.get("checks")
    if isinstance(checks, dict) and checks:
        return all(checks.values())
    if score.get("passed") is True:
        return True
    if score.get("passed") is False:
        return False
    return None


def _empty_bucket() -> dict[str, int]:
    return {
        "total": 0,
        "pass": 0,
        "fail": 0,
        "manual": 0,
        "error": 0,
        "auto_pass": 0,
        "auto_total": 0,
    }


def _add_to_bucket(
    bucket: dict[str, int], status: str, auto_outcome: bool | None = None
) -> None:
    bucket["total"] += 1
    bucket[status] += 1
    if auto_outcome is not None:
        bucket["auto_total"] += 1
        if auto_outcome:
            bucket["auto_pass"] += 1


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate results into a small, readable summary."""
    total = len(results)
    counts = _empty_bucket()
    by_task: dict[str, dict[str, int]] = {}
    by_language: dict[str, dict[str, int]] = {}
    by_variety: dict[str, dict[str, int]] = {}
    by_script: dict[str, dict[str, int]] = {}
    by_difficulty: dict[str, dict[str, int]] = {}
    by_source_type: dict[str, dict[str, int]] = {}
    by_review_status: dict[str, dict[str, int]] = {}
    by_split: dict[str, dict[str, int]] = {}
    passed_cases: list[str] = []
    failed_cases: list[str] = []
    manual_cases: list[str] = []
    error_cases: list[dict[str, str]] = []
    latencies: list[float] = []
    costs: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    token_cases = 0
    cost_cases = 0

    for row in results:
        status = _status(row)
        auto_outcome = _auto_check_outcome(row)
        _add_to_bucket(counts, status, auto_outcome)
        for group, key in (
            (by_task, str(row.get("task", "unknown"))),
            (by_language, str(row.get("language", "unknown"))),
            (by_variety, str(row.get("variety", "unknown"))),
            (by_script, str(row.get("script") or "unknown")),
            (by_difficulty, str(row.get("difficulty", "unknown"))),
            (by_source_type, str(row.get("source_type", "unknown"))),
            (by_review_status, str(row.get("review_status", "unknown"))),
            (by_split, str(row.get("split", "unknown"))),
        ):
            group.setdefault(key, _empty_bucket())
            _add_to_bucket(group[key], status, auto_outcome)

        case_id = str(row.get("case_id", "<unknown>"))
        if status == "pass":
            passed_cases.append(case_id)
        elif status == "fail":
            failed_cases.append(case_id)
        elif status == "manual":
            manual_cases.append(case_id)
        else:
            error_cases.append(
                {"case_id": case_id, "error": str(row.get("error", "unknown error"))}
            )

        try:
            latencies.append(float(row.get("latency_ms", 0.0)))
        except (TypeError, ValueError):
            pass

        usage = row.get("usage")
        if isinstance(usage, dict):
            token_cases += 1
            prompt_tokens += _as_int(usage.get("prompt_tokens"))
            completion_tokens += _as_int(usage.get("completion_tokens"))
            total_tokens += _as_int(usage.get("total_tokens"))

        cost = row.get("cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            cost_cases += 1
            costs.append(float(cost))

    auto_total = counts["auto_total"]
    return {
        "generated_at": _utc_now(),
        "total": total,
        **counts,
        "pass_rate": round(counts["auto_pass"] / auto_total, 4) if auto_total else None,
        "average_latency_ms": round(sum(latencies) / len(latencies), 1)
        if latencies
        else None,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "average_cost_usd": round(sum(costs) / len(costs), 8) if costs else None,
        "costed_cases": cost_cases,
        "prompt_tokens": prompt_tokens if token_cases else None,
        "completion_tokens": completion_tokens if token_cases else None,
        "total_tokens": total_tokens if token_cases else None,
        "token_cases": token_cases,
        "by_task": by_task,
        "by_language": by_language,
        "by_variety": by_variety,
        "by_script": by_script,
        "by_difficulty": by_difficulty,
        "by_source_type": by_source_type,
        "by_review_status": by_review_status,
        "by_split": by_split,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "manual_cases": manual_cases,
        "error_cases": error_cases,
    }


def run_cases(
    cases: list[EvalCase],
    provider: Provider,
    out_dir: str | Path,
    *,
    dataset_path: str | Path | None = None,
    resume: bool = False,
    retry_errors: bool = False,
    force: bool = False,
    progress: ProgressCallback | None = None,
    concurrency: int = 1,
    provider_factory: "Callable[[], Provider] | None" = None,
) -> dict[str, Any]:
    """Run every case and write ``results.jsonl`` plus ``summary.json``.

    With ``concurrency > 1``, cases run on a thread pool. Providers keep
    per-request state (``last_usage``), so each worker thread builds its own
    through ``provider_factory``. Rows are written as they finish; the summary
    and the returned order follow the case order.

    A provider error is recorded for that case and the run continues. This is
    important for long benchmark runs: one rate-limit response should not throw
    away the work already done.
    """
    if resume and force:
        raise ValueError("resume and force cannot be used together")
    if retry_errors and not resume:
        raise ValueError("retry_errors requires resume=True")
    if not cases:
        raise ValueError("no cases to run")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    manifest_path = out_dir / "manifest.json"

    existing_rows: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        if resume:
            existing_rows = _load_rows(results_path)
        elif force:
            results_path.unlink()
        else:
            raise FileExistsError(
                f"{results_path} already exists; use resume=True or force=True"
            )

    old_manifest: dict[str, Any] | None = None
    if resume and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            old_manifest.get("provider") != provider.name
            or old_manifest.get("model") != provider.model
        ):
            raise ValueError(
                "cannot resume: the existing run used "
                f"provider={old_manifest.get('provider')!r}, "
                f"model={old_manifest.get('model')!r}"
            )

    dataset_hash = dataset_sha256(dataset_path) if dataset_path else None
    # JSON round trip, so a resumed run compares like with like
    settings = json.loads(json.dumps(getattr(provider, "settings", None)))
    if old_manifest is not None:
        # Runs made before settings were recorded have nothing to compare
        old_hash = old_manifest.get("dataset_sha256")
        if old_hash and dataset_hash and old_hash != dataset_hash:
            raise ValueError("cannot resume: the dataset changed since the existing run")
        old_settings = old_manifest.get("settings")
        if old_settings is not None and old_settings != settings:
            changed = sorted(
                key
                for key in {*old_settings, *(settings or {})}
                if old_settings.get(key) != (settings or {}).get(key)
            )
            raise ValueError(
                f"cannot resume: the existing run used different settings ({', '.join(changed)})"
            )
    created_at = _utc_now()
    manifest: dict[str, Any] = {
        "created_at": created_at,
        "provider": provider.name,
        "model": provider.model,
        "settings": settings,
        "dataset": str(dataset_path) if dataset_path else None,
        "dataset_sha256": dataset_hash,
        "case_count": len(cases),
        "case_ids": [case.id for case in cases],
    }
    if resume and old_manifest is not None:
        manifest["created_at"] = old_manifest.get("created_at", created_at)
        manifest["resumed_at"] = _utc_now()
        # Do not claim today's settings for rows from a run that never recorded any
        manifest["settings"] = old_manifest.get("settings")
        if manifest["dataset"] is None:
            manifest["dataset"] = old_manifest.get("dataset")
            manifest["dataset_sha256"] = old_manifest.get("dataset_sha256")
        old_ids = old_manifest.get("case_ids")
        if isinstance(old_ids, list):
            merged_ids = [cid for cid in old_ids if isinstance(cid, str)]
            seen = set(merged_ids)
            for case in cases:
                if case.id not in seen:
                    merged_ids.append(case.id)
                    seen.add(case.id)
            manifest["case_ids"] = merged_ids
            manifest["case_count"] = len(merged_ids)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def run_one(case: EvalCase, prov: Provider) -> dict[str, Any]:
        started = time.perf_counter()
        setattr(prov, "last_usage", None)
        setattr(prov, "last_cost_usd", None)
        try:
            output: str | None = prov.complete(case)
            error: str | None = None
        except Exception as exc:  # keep the run alive after a provider failure
            output = None
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000
        usage = getattr(prov, "last_usage", None)
        cost_usd = getattr(prov, "last_cost_usd", None)
        score = None if error else score_case(case, output or "").to_dict()
        return RunResult(
            case_id=case.id,
            task=case.task.value,
            language=case.language.value,
            variety=case.variety.value,
            script=case.script.value,
            region=case.region,
            tags=list(case.tags),
            difficulty=case.difficulty.value,
            source_type=case.source_type.value,
            review_status=case.review_status.value,
            split=case.split.value,
            provider=prov.name,
            model=prov.model,
            output=output,
            latency_ms=latency_ms,
            error=error,
            score=score,
            usage=usage,
            cost_usd=cost_usd,
            timestamp=_utc_now(),
        ).to_dict()

    retrying_ids: set[str] = set()
    if retry_errors:
        retrying_ids = {
            case.id
            for case in cases
            if case.id in existing_rows and bool(existing_rows[case.id].get("error"))
        }
        if retrying_ids:
            for cid in retrying_ids:
                existing_rows.pop(cid, None)
            _write_rows(results_path, existing_rows)

    by_id: dict[str, dict[str, Any]] = dict(existing_rows)
    todo = [case for case in cases if case.id not in existing_rows]
    mode = "a" if resume else "w"
    done = len(cases) - len(todo)
    with results_path.open(mode, encoding="utf-8") as handle:
        if concurrency <= 1 or provider_factory is None:
            for case in todo:
                row = run_one(case, provider)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                by_id[case.id] = row
                done += 1
                if progress is not None:
                    progress(done, len(cases), row)
        else:
            import threading
            from concurrent.futures import ThreadPoolExecutor, as_completed

            local = threading.local()
            lock = threading.Lock()
            worker_providers: list[Any] = []

            def worker(case: EvalCase) -> dict[str, Any]:
                if not hasattr(local, "provider"):
                    local.provider = provider_factory()
                    with lock:
                        worker_providers.append(local.provider)
                return run_one(case, local.provider)

            try:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = {pool.submit(worker, case): case for case in todo}
                    for future in as_completed(futures):
                        row = future.result()
                        with lock:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                            handle.flush()
                            by_id[futures[future].id] = row
                            done += 1
                            if progress is not None:
                                progress(done, len(cases), row)
            finally:
                for wp in worker_providers:
                    close_fn = getattr(wp, "close", None)
                    if callable(close_fn):
                        close_fn()

    if resume:
        ordered_ids: list[str] = []
        seen_ids: set[str] = set()
        for cid in manifest.get("case_ids", []):
            if cid in by_id and cid not in seen_ids:
                ordered_ids.append(cid)
                seen_ids.add(cid)
        for cid in by_id:
            if cid not in seen_ids:
                ordered_ids.append(cid)
                seen_ids.add(cid)
        results: list[dict[str, Any]] = [by_id[cid] for cid in ordered_ids]
    else:
        results = [by_id[case.id] for case in cases if case.id in by_id]

    summary = summarize(results)
    summary.update(
        {
            "provider": provider.name,
            "model": provider.model,
            "dataset": manifest.get("dataset"),
            "dataset_sha256": manifest.get("dataset_sha256"),
            "created_at": manifest["created_at"],
            "finished_at": _utc_now(),
            "results_path": str(results_path),
        }
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def rescore_run(
    run_dir: str | Path,
    *,
    dataset_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Re-score persisted raw model outputs without re-querying any provider.

    Reads ``results.jsonl`` from ``run_dir``, applies current ``score_case``
    scoring against ``dataset_path`` (defaulting to the path recorded in
    ``manifest.json``), and writes updated ``results.jsonl``, ``summary.json``,
    and ``manifest.json`` either in-place or into ``out_dir``.
    """
    src_dir = Path(run_dir)
    src_results_path = src_dir / "results.jsonl"
    if not src_results_path.exists():
        raise ValueError(f"results not found: {src_results_path}")

    manifest: dict[str, Any] = {}
    src_manifest_path = src_dir / "manifest.json"
    if src_manifest_path.exists():
        try:
            loaded_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{src_manifest_path}: invalid JSON: {exc}") from exc
        if isinstance(loaded_manifest, dict):
            manifest = dict(loaded_manifest)

    resolved_dataset: str | Path | None = dataset_path or manifest.get("dataset")
    if not resolved_dataset:
        raise ValueError(
            "dataset path not found in manifest; pass --dataset explicitly"
        )

    cases = {case.id: case for case in load_cases(resolved_dataset)}
    dataset_hash = dataset_sha256(resolved_dataset)
    rows = _load_rows(src_results_path)

    updated_rows: dict[str, dict[str, Any]] = {}
    rescored_count = 0
    for case_id, row in rows.items():
        new_row = dict(row)
        case = cases.get(case_id)
        if case is not None:
            new_row["task"] = case.task.value
            new_row["language"] = case.language.value
            new_row["variety"] = case.variety.value
            new_row["script"] = case.script.value
            new_row["region"] = case.region
            new_row["tags"] = list(case.tags)
            new_row["difficulty"] = case.difficulty.value
            new_row["source_type"] = case.source_type.value
            new_row["review_status"] = case.review_status.value
            new_row["split"] = case.split.value
            if not new_row.get("error"):
                new_row["score"] = score_case(case, new_row.get("output") or "").to_dict()
                rescored_count += 1
        updated_rows[case_id] = new_row

    dst_dir = Path(out_dir) if out_dir is not None else src_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_results_path = dst_dir / "results.jsonl"
    _write_rows(dst_results_path, updated_rows)

    now = _utc_now()
    if manifest:
        manifest["dataset"] = str(resolved_dataset)
        manifest["dataset_sha256"] = dataset_hash
        manifest["rescored_at"] = now
        (dst_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    first_row = next(iter(updated_rows.values()), {})
    provider_name = manifest.get("provider") or first_row.get("provider")
    model_name = manifest.get("model") or first_row.get("model")

    summary = summarize(list(updated_rows.values()))
    summary.update(
        {
            "provider": provider_name,
            "model": model_name,
            "dataset": str(resolved_dataset),
            "dataset_sha256": dataset_hash,
            "created_at": manifest.get("created_at"),
            "rescored_at": now,
            "rescored_cases": rescored_count,
            "finished_at": now,
            "results_path": str(dst_results_path),
        }
    )
    (dst_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary

"""Comparison and review-export helpers for AMB runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .dataset import load_cases


def load_run_summary(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "summary.json"
    if not path.exists():
        raise ValueError(f"summary not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: summary must be an object")
    return data


def _escape_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _model_label(summary: dict[str, Any]) -> str:
    model = summary.get("model") or "<unknown>"
    provider = summary.get("provider")
    return f"{provider}/{model}" if provider else str(model)


def _format_rate(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1%}"


def _format_cost(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):.4f}"


def _format_latency(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.0f} ms"


def compare_markdown(
    summaries: list[dict[str, Any]],
    *,
    by: str = "task",
    title: str | None = None,
) -> str:
    if not summaries:
        raise ValueError("no summaries to compare")

    lines: list[str] = []
    if title:
        lines.append(f"# {title}")
        lines.append("")

    lines.append("## Overall")
    lines.append("")
    headers = [
        "Model",
        "Cases",
        "Pass",
        "Fail",
        "Manual",
        "Error",
        "Pass rate",
        "Avg latency",
        "Total cost",
    ]
    rows: list[list[Any]] = []
    for summary in summaries:
        rows.append(
            [
                _model_label(summary),
                summary.get("total", 0),
                summary.get("pass", 0),
                summary.get("fail", 0),
                summary.get("manual", 0),
                summary.get("error", 0),
                _format_rate(summary.get("pass_rate")),
                _format_latency(summary.get("average_latency_ms")),
                _format_cost(summary.get("total_cost_usd")),
            ]
        )
    lines.append(markdown_table(headers, rows))
    lines.append("")

    key = f"by_{by}"
    all_keys = sorted(
        {str(k) for summary in summaries for k in (summary.get(key) or {})}
    )
    if all_keys:
        lines.append(f"## Pass rate by {by}")
        lines.append("")
        headers = ["Model"] + all_keys
        rows = []
        for summary in summaries:
            bucket = summary.get(key) or {}
            row: list[Any] = [_model_label(summary)]
            for bucket_key in all_keys:
                counts = bucket.get(bucket_key)
                if not counts:
                    row.append("n/a")
                    continue
                if "auto_total" in counts and "auto_pass" in counts:
                    auto_passed = int(counts.get("auto_pass", 0))
                    auto_scored = int(counts.get("auto_total", 0))
                    row.append(
                        f"{auto_passed}/{auto_scored}" if auto_scored else "n/a"
                    )
                else:
                    scored = int(counts.get("pass", 0)) + int(counts.get("fail", 0))
                    row.append(
                        f"{counts.get('pass', 0)}/{scored}" if scored else "n/a"
                    )
            rows.append(row)
        lines.append(markdown_table(headers, rows))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


REVIEW_FIELDS = [
    "case_id",
    "task",
    "language",
    "variety",
    "region",
    "script",
    "difficulty",
    "tags",
    "prompt",
    "reference",
    "model",
    "provider",
    "model_output",
    "automatic_result",
    "automatic_reasons",
    "manual_review_required",
    "rubric",
    "latency_ms",
    "cost_usd",
    "review_status",
    "reviewer",
    "human_score",
    "human_notes",
]


def _score_label(score: dict[str, Any] | None, *, error: str | None = None) -> str:
    if error:
        return "error"
    score = score or {}
    if score.get("passed") is True:
        return "pass"
    if score.get("passed") is False:
        return "fail"
    return "manual"


def _manifest_dataset(run_dir: Path) -> Path | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    dataset = manifest.get("dataset")
    return Path(dataset) if isinstance(dataset, str) and dataset else None


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralize_csv_cell(value: Any) -> Any:
    """Prefix spreadsheet formula triggers so Excel/Sheets won't execute them."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def export_review(
    run_dir: str | Path,
    out_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    fmt: str = "csv",
    only_manual: bool = False,
) -> int:
    run_dir = Path(run_dir)
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise ValueError(f"results not found: {results_path}")

    if dataset_path is None:
        dataset_path = _manifest_dataset(run_dir)
    if dataset_path is None:
        raise ValueError(
            "dataset path not found in manifest; pass --dataset explicitly"
        )
    cases = {case.id: case for case in load_cases(dataset_path)}

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        # not splitlines(): it also breaks on U+2028, which JSON leaves unescaped
        results_path.read_text(encoding="utf-8").split("\n"), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{results_path}:{line_number}: invalid JSON: {exc}") from exc
        case = cases.get(result.get("case_id"))
        if case is None:
            continue
        error = result.get("error")
        score = result.get("score") or {}
        if only_manual and score.get("manual_review_required") is not True:
            continue
        reasons = [str(reason) for reason in (score.get("reasons") or [])]
        if error:
            reasons.append(str(error))
        rows.append(
            {
                "case_id": case.id,
                "task": case.task.value,
                "language": case.language.value,
                "variety": case.variety.value,
                "region": case.region or "",
                "script": case.script.value,
                "difficulty": case.difficulty.value,
                "tags": "; ".join(case.tags),
                "prompt": case.prompt,
                "reference": case.reference or "",
                "model": result.get("model", ""),
                "provider": result.get("provider", ""),
                "model_output": result.get("output") or "",
                "automatic_result": _score_label(score, error=error),
                "automatic_reasons": "; ".join(reasons),
                "manual_review_required": score.get("manual_review_required", False),
                "rubric": "; ".join(case.rubric),
                "latency_ms": result.get("latency_ms", ""),
                "cost_usd": result.get("cost_usd", ""),
                "review_status": case.review_status.value,
                "reviewer": case.reviewer or "",
                "human_score": "",
                "human_notes": "",
            }
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif fmt == "csv":
        # utf-8-sig keeps Arabic readable when the CSV is opened in Excel.
        with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _neutralize_csv_cell(v) for k, v in row.items()})
    else:
        raise ValueError(f"unsupported review format: {fmt!r}")
    return len(rows)

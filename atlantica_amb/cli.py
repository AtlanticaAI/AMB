"""Command-line interface for the Atlantica evaluation harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from .dataset import DatasetError, check_manifest, filter_cases, load_cases
from .model_config import load_model_configs
from .providers import MockProvider, OpenAICompatibleProvider, Provider
from .reporting import compare_markdown, export_review, load_run_summary
from .runner import rescore_run, run_cases
from .schema import Language, Split, Task


def _counts(values: list[str]) -> str:
    counts = Counter(values)
    return ", ".join(f"{key}={counts[key]}" for key in sorted(counts))


def _print_dataset_summary(cases) -> None:
    print(f"  by task:       {_counts([case.task.value for case in cases])}")
    print(f"  by language:   {_counts([case.language.value for case in cases])}")
    print(f"  by variety:    {_counts([case.variety.value for case in cases])}")
    print(f"  by script:     {_counts([case.script.value for case in cases])}")
    print(f"  by difficulty: {_counts([case.difficulty.value for case in cases])}")
    print(f"  by split:      {_counts([case.split.value for case in cases])}")
    review = Counter(case.review_status.value for case in cases)
    print(f"  review:        {_counts([key for key in review for _ in range(review[key])])}")


def _cmd_validate(args: argparse.Namespace) -> int:
    cases = load_cases(args.dataset)
    version = check_manifest(args.dataset)
    print(f"OK: {len(cases)} cases in {args.dataset}")
    if version:
        print(f"  manifest:      sha256 matches, version {version}")
    _print_dataset_summary(cases)
    review = Counter(case.review_status.value for case in cases)
    if review["draft"]:
        print(
            f"WARNING: {review['draft']} cases are marked review_status='draft'; "
            "treat them as draft data."
        )
    if review["ai_reviewed"]:
        print(
            f"WARNING: {review['ai_reviewed']} cases were reviewed only by an AI "
            "model (review_status='ai_reviewed')."
        )
    not_native = sum(
        1 for case in cases if case.metadata.get("native_review") != "done"
    )
    if not_native:
        print(f"WARNING: {not_native} cases have no recorded native-speaker review.")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cases = filter_cases(
        load_cases(args.dataset),
        split=args.split,
        task=args.task,
        language=args.language,
        limit=args.limit,
    )
    if not cases:
        print("No cases matched the filters.")
        return 0
    print(
        f"{'ID':<32} {'TASK':<16} {'LANG':<10} {'VARIETY':<16} "
        f"{'SCRIPT':<9} {'DIFF':<7} {'SPLIT':<7} REVIEW"
    )
    print("-" * 118)
    for case in cases:
        print(
            f"{case.id:<32} {case.task.value:<16} {case.language.value:<10} "
            f"{case.variety.value:<16} {case.script.value:<9} "
            f"{case.difficulty.value:<7} {case.split.value:<7} "
            f"{case.review_status.value}"
        )
    print(f"\n{len(cases)} case(s)")
    return 0


_DEFAULT_CONFIG = "configs/models.json"
_REPO_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models.json"


def _resolve_config_path(config_arg: str) -> Path:
    path = Path(config_arg)
    if path.exists():
        return path
    if config_arg == _DEFAULT_CONFIG and _REPO_DEFAULT_CONFIG.exists():
        return _REPO_DEFAULT_CONFIG
    return path


def _parse_extra_body(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--extra-body must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--extra-body must be a JSON object")
    return parsed


def _make_provider(args: argparse.Namespace) -> Provider:
    cli_extra_body = _parse_extra_body(args.extra_body)
    if args.model_config:
        configs = load_model_configs(_resolve_config_path(args.config))
        try:
            config = configs[args.model_config]
        except KeyError:
            available = ", ".join(sorted(configs))
            raise ValueError(
                f"unknown model config {args.model_config!r}; available: {available}"
            ) from None
        if config.provider == "mock":
            return MockProvider(model=config.model)
        if config.provider != "openai":
            raise ValueError(
                f"model config {args.model_config!r}: unsupported provider "
                f"{config.provider!r}"
            )
        api_key = os.environ.get(config.api_key_env, "")
        if not api_key:
            raise ValueError(
                f"environment variable {config.api_key_env!r} is not set; "
                "export the API key for this model config"
            )
        merged_extra_body: dict | None = None
        if config.extra_body or cli_extra_body:
            merged_extra_body = {**(config.extra_body or {}), **(cli_extra_body or {})}
        return OpenAICompatibleProvider(
            model=config.model,
            base_url=config.base_url,
            api_key=api_key,
            temperature=(
                args.temperature if args.temperature is not None else config.temperature
            ),
            max_tokens=(
                args.max_tokens if args.max_tokens is not None else config.max_tokens
            ),
            timeout=args.timeout if args.timeout is not None else config.timeout,
            prompt_usd_per_million=(
                args.prompt_usd_per_million
                if args.prompt_usd_per_million is not None
                else config.prompt_usd_per_million
            ),
            completion_usd_per_million=(
                args.completion_usd_per_million
                if args.completion_usd_per_million is not None
                else config.completion_usd_per_million
            ),
            extra_body=merged_extra_body,
            merge_system=(
                args.merge_system
                if args.merge_system is not None
                else config.merge_system
            ),
        )

    provider_name = args.provider or "mock"
    if provider_name == "mock":
        return MockProvider(model=args.model or "mock-v1")

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise ValueError(
            f"environment variable {args.api_key_env!r} is not set; "
            "export your API key or choose --provider mock"
        )
    if not args.model:
        raise ValueError("--model is required when --provider openai is used")

    extra_headers: dict[str, str] = {}
    site_url = os.environ.get("OPENROUTER_SITE_URL")
    app_name = os.environ.get("OPENROUTER_APP_NAME")
    if site_url:
        extra_headers["HTTP-Referer"] = site_url
    if app_name:
        extra_headers["X-Title"] = app_name

    return OpenAICompatibleProvider(
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        temperature=0.0 if args.temperature is None else args.temperature,
        max_tokens=512 if args.max_tokens is None else args.max_tokens,
        timeout=60.0 if args.timeout is None else args.timeout,
        extra_headers=extra_headers,
        prompt_usd_per_million=args.prompt_usd_per_million,
        completion_usd_per_million=args.completion_usd_per_million,
        extra_body=cli_extra_body,
        merge_system=bool(args.merge_system),
    )


def _progress(index: int, total: int, row: dict) -> None:
    if row.get("error"):
        label = "ERROR"
    else:
        score = row.get("score") or {}
        if score.get("passed") is True:
            label = "PASS"
        elif score.get("passed") is False:
            label = "FAIL"
        else:
            label = "MANUAL"
    print(
        f"[{index:>3}/{total}] {row.get('case_id', '?'):<34} "
        f"{label:<6} {float(row.get('latency_ms', 0)):>8.0f} ms"
    )


def _cmd_run(args: argparse.Namespace) -> int:
    cases = filter_cases(
        load_cases(args.dataset),
        split=args.split,
        task=args.task,
        language=args.language,
        limit=args.limit,
    )
    if not cases:
        print("No cases matched the filters.")
        return 2

    provider = _make_provider(args)
    out_dir = Path(args.out)
    resume = bool(args.resume or args.retry_errors)
    if resume:
        if args.retry_errors:
            print(
                f"Resuming run in {out_dir}; completed cases will be skipped "
                "and errored cases will be retried."
            )
        else:
            print(f"Resuming run in {out_dir}; completed cases will be skipped.")
    print(
        f"Running {len(cases)} case(s) with provider={provider.name!r}, "
        f"model={provider.model!r}"
    )

    try:
        summary = run_cases(
            cases,
            provider,
            out_dir,
            dataset_path=args.dataset,
            resume=resume,
            retry_errors=args.retry_errors,
            force=args.force,
            progress=_progress,
            concurrency=args.concurrency,
            provider_factory=(lambda: _make_provider(args)) if args.concurrency > 1 else None,
        )
    finally:
        close_fn = getattr(provider, "close", None)
        if callable(close_fn):
            close_fn()

    print()
    print(f"Run complete: {summary['total']} case(s)")
    print(f"  pass:          {summary['pass']}")
    print(f"  fail:          {summary['fail']}")
    print(f"  manual review: {summary['manual']}")
    print(f"  errors:        {summary['error']}")
    if summary["pass_rate"] is not None:
        print(f"  automatic pass rate: {summary['pass_rate']:.1%}")
    if summary["average_latency_ms"] is not None:
        print(f"  average latency: {summary['average_latency_ms']:.0f} ms")
    if summary["total_cost_usd"] is not None:
        print(f"  total cost:      ${summary['total_cost_usd']:.6f}")
        if summary["average_cost_usd"] is not None:
            print(f"  average cost:    ${summary['average_cost_usd']:.6f}")
    if summary["total_tokens"] is not None:
        print(
            f"  tokens:          {summary['total_tokens']} "
            f"(prompt {summary['prompt_tokens']}, "
            f"completion {summary['completion_tokens']})"
        )
    print(f"  results: {summary['results_path']}")
    print(f"  summary: {out_dir / 'summary.json'}")

    if summary["manual_cases"]:
        shown = ", ".join(summary["manual_cases"][:8])
        suffix = "..." if len(summary["manual_cases"]) > 8 else ""
        print(f"  needs review: {shown}{suffix}")
    if summary["error_cases"]:
        print("  errors:")
        for item in summary["error_cases"][:5]:
            print(f"    - {item['case_id']}: {item['error'][:200]}")

    return 1 if summary["error_cases"] else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    summaries = []
    for run_dir in args.runs:
        try:
            summaries.append(load_run_summary(run_dir))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    text = compare_markdown(summaries, by=args.by, title=args.title)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text, end="")
    return 0


def _cmd_review_export(args: argparse.Namespace) -> int:
    try:
        count = export_review(
            args.run,
            args.out,
            dataset_path=args.dataset,
            fmt=args.format,
            only_manual=args.only_manual,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {count} review row(s) to {args.out}")
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    summary = rescore_run(
        args.run,
        dataset_path=args.dataset,
        out_dir=args.out,
    )
    out_dir = Path(args.out) if args.out else Path(args.run)
    print(
        f"Rescored {summary.get('rescored_cases', 0)} case(s) "
        f"({summary['total']} total)"
    )
    print(f"  pass:          {summary['pass']}")
    print(f"  fail:          {summary['fail']}")
    print(f"  manual review: {summary['manual']}")
    print(f"  errors:        {summary['error']}")
    if summary["pass_rate"] is not None:
        print(f"  automatic pass rate: {summary['pass_rate']:.1%}")
    print(f"  results: {summary['results_path']}")
    print(f"  summary: {out_dir / 'summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amb",
        description="Run Atlantica Moroccan Benchmark (AMB) evaluations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate a JSONL dataset")
    validate.add_argument("dataset")
    validate.set_defaults(func=_cmd_validate)

    list_parser = subparsers.add_parser("list", help="list cases in a dataset")
    list_parser.add_argument("dataset")
    list_parser.add_argument("--split", choices=[item.value for item in Split])
    list_parser.add_argument("--task", choices=[item.value for item in Task])
    list_parser.add_argument("--language", choices=[item.value for item in Language])
    list_parser.add_argument("--limit", type=int)
    list_parser.set_defaults(func=_cmd_list)

    compare = subparsers.add_parser("compare", help="compare multiple runs")
    compare.add_argument("runs", nargs="+")
    compare.add_argument("--out", help="write a Markdown report to this path")
    compare.add_argument(
        "--by",
        choices=[
            "task",
            "language",
            "variety",
            "script",
            "difficulty",
            "source_type",
            "review_status",
            "split",
        ],
        default="task",
    )
    compare.add_argument("--title")
    compare.set_defaults(func=_cmd_compare)

    rescore = subparsers.add_parser(
        "rescore",
        help="re-score saved outputs without re-querying providers",
    )
    rescore.add_argument("run", help="existing run directory containing results.jsonl")
    rescore.add_argument("--dataset", help="override the dataset path")
    rescore.add_argument(
        "--out",
        help="write rescored outputs to a new directory instead of updating in place",
    )
    rescore.set_defaults(func=_cmd_rescore)

    review = subparsers.add_parser("review", help="review workflow")
    review_sub = review.add_subparsers(dest="review_command", required=True)
    review_export = review_sub.add_parser("export", help="export a run for review")
    review_export.add_argument("run")
    review_export.add_argument("--out", required=True)
    review_export.add_argument("--dataset", help="override the dataset path")
    review_export.add_argument("--format", choices=["csv", "jsonl"], default="csv")
    review_export.add_argument("--only-manual", action="store_true")
    review_export.set_defaults(func=_cmd_review_export)

    run = subparsers.add_parser("run", help="run a dataset against a model")
    run.add_argument("dataset")
    run.add_argument("--provider", choices=["mock", "openai"], default=None)
    run.add_argument("--model", help="provider model id for ad-hoc runs")
    run.add_argument(
        "--model-config",
        help="named model config from --config (recommended)",
    )
    run.add_argument(
        "--config",
        default="configs/models.json",
        help="named model config file (default: configs/models.json)",
    )
    run.add_argument(
        "--base-url",
        default="https://openrouter.ai/api/v1",
        help="OpenAI-compatible base URL (default: OpenRouter)",
    )
    run.add_argument(
        "--api-key-env",
        default="OPENROUTER_API_KEY",
        help="environment variable holding the API key",
    )
    run.add_argument("--out", required=True, help="output directory for this run")
    run.add_argument("--split", choices=[item.value for item in Split])
    run.add_argument("--task", choices=[item.value for item in Task])
    run.add_argument("--language", choices=[item.value for item in Language])
    run.add_argument("--limit", type=int)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--retry-errors",
        action="store_true",
        help="re-run previously errored cases when resuming a run",
    )
    run.add_argument("--force", action="store_true")
    run.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature (default: 0.0, or model config value)",
    )
    run.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="maximum completion tokens (default: 512, or model config value)",
    )
    run.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP timeout in seconds (default: 60.0, or model config value)",
    )
    run.add_argument(
        "--merge-system",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fold the system prompt into the user turn (templates without a system role)",
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="parallel requests (each worker gets its own provider)",
    )
    run.add_argument(
        "--extra-body",
        default=None,
        help='JSON merged into each request, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'',
    )
    run.add_argument(
        "--prompt-usd-per-million",
        type=float,
        default=None,
        help="prompt price for ad-hoc cost tracking",
    )
    run.add_argument(
        "--completion-usd-per-million",
        type=float,
        default=None,
        help="completion price for ad-hoc cost tracking",
    )
    run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

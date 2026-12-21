import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.providers import FixedProvider
from atlantica_amb.runner import run_cases
from atlantica_amb.schema import EvalCase


def make_cases():
    return [
        EvalCase.from_dict(
            {
                "id": "a",
                "task": "translation",
                "language": "darija",
                "script": "arabic",
                "prompt": "Translate: peace",
                "reference": "salam",
                "checks": {"must_include": ["salam"], "min_similarity": 0.5},
            }
        ),
        EvalCase.from_dict(
            {
                "id": "b",
                "task": "generation",
                "language": "darija",
                "script": "arabic",
                "prompt": "Write a greeting.",
                "rubric": ["Natural Darija", "Friendly"],
            }
        ),
    ]


class FailIfCalledProvider:
    name = "fixed"
    model = "fixed-v1"

    def complete(self, case):
        raise AssertionError("provider should not be called when resuming")


class UsageProvider:
    name = "usage"
    model = "usage-v1"

    def complete(self, case):
        self.last_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        }
        self.last_cost_usd = 0.001
        return "salam"


class RunnerTests(unittest.TestCase):
    def test_run_writes_results_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["pass"], 1)
            self.assertEqual(summary["manual"], 1)
            self.assertEqual(summary["fail"], 0)
            self.assertEqual(summary["error"], 0)
            self.assertEqual(summary["pass_rate"], 1.0)

            results_path = Path(tmp) / "results.jsonl"
            rows = [
                json.loads(line)
                for line in results_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([row["case_id"] for row in rows], ["a", "b"])
            self.assertEqual(rows[0]["score"]["passed"], True)
            self.assertIsNone(rows[1]["score"]["passed"])
            self.assertTrue(rows[1]["score"]["manual_review_required"])

            summary_file = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary_file["manual_cases"], ["b"])
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["case_ids"], ["a", "b"])

    def test_refuses_to_overwrite_without_resume_or_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = FixedProvider({"a": "salam", "b": "salam"})
            run_cases(make_cases(), provider, tmp)
            with self.assertRaises(FileExistsError):
                run_cases(make_cases(), provider, tmp)

    def test_resume_skips_completed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            summary = run_cases(
                make_cases(),
                FailIfCalledProvider(),
                tmp,
                resume=True,
            )
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["error"], 0)
            self.assertEqual(summary["pass"], 1)
            self.assertEqual(summary["manual"], 1)

    def test_resume_rejects_a_different_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            with self.assertRaises(ValueError):
                run_cases(
                    make_cases(),
                    FixedProvider({"a": "salam", "b": "salam"}, model="other-model"),
                    tmp,
                    resume=True,
                )

    def test_force_replaces_an_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "wrong", "b": "wrong"}),
                tmp,
            )
            summary = run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
                force=True,
            )
            self.assertEqual(summary["pass"], 1)
            rows = (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)

    def test_provider_error_is_recorded_and_run_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                make_cases(),
                FixedProvider({"b": "salam"}),  # no output for "a"
                tmp,
            )
            self.assertEqual(summary["error"], 1)
            self.assertEqual(summary["pass"], 0)
            self.assertEqual(summary["manual"], 1)
            self.assertEqual(summary["error_cases"][0]["case_id"], "a")
            rows = (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)

    def test_records_usage_and_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(make_cases()[:1], UsageProvider(), tmp)
            self.assertEqual(summary["total_cost_usd"], 0.001)
            self.assertEqual(summary["total_tokens"], 30)
            self.assertEqual(summary["prompt_tokens"], 10)
            self.assertEqual(summary["completion_tokens"], 20)
            row = json.loads(
                (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(row["usage"]["total_tokens"], 30)
            self.assertEqual(row["cost_usd"], 0.001)

    def test_by_script_groups_by_actual_script(self):
        cases = [
            EvalCase.from_dict(
                {
                    "id": "s-ar",
                    "task": "translation",
                    "language": "darija",
                    "script": "arabic",
                    "prompt": "p1",
                    "reference": "salam",
                    "checks": {"must_include": ["salam"]},
                }
            ),
            EvalCase.from_dict(
                {
                    "id": "s-tif",
                    "task": "translation",
                    "language": "tamazight",
                    "script": "tifinagh",
                    "prompt": "p2",
                    "reference": "ⴰⵣⵓⵍ",
                    "checks": {"must_include": ["ⴰⵣⵓⵍ"]},
                }
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                cases,
                FixedProvider({"s-ar": "salam", "s-tif": "ⴰⵣⵓⵍ"}),
                tmp,
            )
            self.assertNotIn("unknown", summary["by_script"])
            self.assertEqual(summary["by_script"]["arabic"]["pass"], 1)
            self.assertEqual(summary["by_script"]["tifinagh"]["pass"], 1)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([row["script"] for row in rows], ["arabic", "tifinagh"])

    def test_resume_retry_errors_and_preserve_manifest_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = run_cases(
                make_cases(),
                FixedProvider({"b": "salam"}),  # case "a" errors
                tmp,
            )
            self.assertEqual(first["error"], 1)
            # Resume with a filtered subset and retry_errors=True:
            # case "a" is retried and succeeds, while manifest retains ["a", "b"].
            resumed = run_cases(
                make_cases()[:1],
                FixedProvider({"a": "salam"}),
                tmp,
                resume=True,
                retry_errors=True,
            )
            self.assertEqual(resumed["error"], 0)
            self.assertEqual(resumed["pass"], 1)
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["case_ids"], ["a", "b"])
            self.assertEqual(manifest["case_count"], 2)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            # No duplicate rows for retried case "a"
            self.assertEqual(sorted(row["case_id"] for row in rows), ["a", "b"])
            a_row = next(row for row in rows if row["case_id"] == "a")
            self.assertIsNone(a_row["error"])
            self.assertTrue(a_row["score"]["passed"])


class ReasoningAndExtraBodyTests(unittest.TestCase):
    def test_strip_reasoning_blocks(self) -> None:
        from atlantica_amb.providers import strip_reasoning

        self.assertEqual(strip_reasoning("<think>\nhmm\n</think>\n\nبغيت نمشي"), "بغيت نمشي")
        self.assertEqual(strip_reasoning("<|channel>thought\n<channel|>salam"), "salam")
        self.assertEqual(strip_reasoning("no reasoning here"), "no reasoning here")
        # Only a leading block is removed.
        self.assertEqual(strip_reasoning("a <think>x</think>"), "a <think>x</think>")
        # Truncated unclosed reasoning blocks are stripped too.
        self.assertEqual(strip_reasoning("<think>\ntruncated reasoning without close"), "")
        self.assertEqual(strip_reasoning("  <|channel>thought\ntruncated gemma"), "")

    def test_extra_body_and_user_agent_header(self) -> None:
        import json as _json
        from unittest import mock

        from atlantica_amb.providers import DEFAULT_USER_AGENT, OpenAICompatibleProvider
        from atlantica_amb.schema import EvalCase

        sent = {}
        headers = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return _json.dumps({"choices": [{"message": {"content": None}}]}).encode()

        def fake_urlopen(request, timeout):
            sent.update(_json.loads(request.data.decode()))
            headers.update(dict(request.header_items()))
            return _Resp()

        provider = OpenAICompatibleProvider(
            model="m", base_url="http://x/v1", max_tokens=5,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 999},
        )
        case = EvalCase.from_dict({"id": "c1", "task": "translation", "language": "darija",
                                   "prompt": "p", "reference": "r"})
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            out = provider.complete(case)
        self.assertEqual(out, "")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent["max_tokens"], 5)
        self.assertEqual(headers.get("User-agent"), DEFAULT_USER_AGENT)

    def test_retries_on_transient_429_and_503(self) -> None:
        import io
        import json as _json
        import urllib.error
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider, ProviderError
        from atlantica_amb.schema import EvalCase

        case = EvalCase.from_dict(
            {
                "id": "c1",
                "task": "translation",
                "language": "darija",
                "prompt": "p",
                "reference": "r",
            }
        )

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return _json.dumps({"choices": [{"message": {"content": "salam"}}]}).encode()

        calls = {"count": 0}
        sleeps: list[float] = []

        def flaky_urlopen(request, timeout):
            calls["count"] += 1
            if calls["count"] == 1:
                raise urllib.error.HTTPError(
                    request.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"rate limit")
                )
            if calls["count"] == 2:
                raise urllib.error.HTTPError(
                    request.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"unavailable")
                )
            return _Resp()

        provider = OpenAICompatibleProvider(
            model="m", base_url="http://x/v1", max_retries=2, retry_backoff_seconds=0.5
        )
        with (
            mock.patch("urllib.request.urlopen", flaky_urlopen),
            mock.patch("atlantica_amb.providers.time.sleep", sleeps.append),
        ):
            out = provider.complete(case)
        self.assertEqual(out, "salam")
        self.assertEqual(calls["count"], 3)
        self.assertEqual(sleeps, [0.5, 1.0])

        # Non-retryable 400 fails immediately without retrying.
        bad_calls = {"count": 0}

        def bad_request_urlopen(request, timeout):
            bad_calls["count"] += 1
            raise urllib.error.HTTPError(
                request.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad")
            )

        with (
            mock.patch("urllib.request.urlopen", bad_request_urlopen),
            mock.patch("atlantica_amb.providers.time.sleep"),
        ):
            with self.assertRaises(ProviderError):
                provider.complete(case)
        self.assertEqual(bad_calls["count"], 1)


class ConcurrencyTests(unittest.TestCase):
    def test_concurrent_run_matches_sequential(self) -> None:
        import tempfile

        from atlantica_amb.providers import MockProvider
        from atlantica_amb.runner import run_cases
        from atlantica_amb.schema import EvalCase

        cases = [EvalCase.from_dict({"id": f"c{i}", "task": "translation", "language": "darija",
                                     "prompt": f"p{i}", "reference": f"r{i}",
                                     "checks": {"must_include": [f"r{i}"]}}) for i in range(25)]
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            seq = run_cases(cases, MockProvider(), a)
            par = run_cases(cases, MockProvider(), b, concurrency=8, provider_factory=MockProvider)
            self.assertEqual(seq["pass"], par["pass"])
            self.assertEqual(seq["total"], par["total"])
            import json as _json
            with open(f"{b}/results.jsonl", encoding="utf-8") as handle:
                rows = [_json.loads(line) for line in handle]
            self.assertEqual(sorted(r["case_id"] for r in rows), sorted(c.id for c in cases))


if __name__ == "__main__":
    unittest.main()

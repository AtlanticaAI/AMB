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


if __name__ == "__main__":
    unittest.main()


class ReasoningAndExtraBodyTests(unittest.TestCase):
    def test_strip_reasoning_blocks(self) -> None:
        from atlantica_amb.providers import strip_reasoning

        self.assertEqual(strip_reasoning("<think>\nhmm\n</think>\n\nبغيت نمشي"), "بغيت نمشي")
        self.assertEqual(strip_reasoning("<|channel>thought\n<channel|>salam"), "salam")
        self.assertEqual(strip_reasoning("no reasoning here"), "no reasoning here")
        # Only a leading block is removed.
        self.assertEqual(strip_reasoning("a <think>x</think>"), "a <think>x</think>")

    def test_extra_body_is_merged_without_overriding(self) -> None:
        import json as _json
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider
        from atlantica_amb.schema import EvalCase

        sent = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return _json.dumps({"choices": [{"message": {"content": None}}]}).encode()

        def fake_urlopen(request, timeout):
            sent.update(_json.loads(request.data.decode()))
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
            rows = [_json.loads(l) for l in open(f"{b}/results.jsonl", encoding="utf-8")]
            self.assertEqual(sorted(r["case_id"] for r in rows), sorted(c.id for c in cases))

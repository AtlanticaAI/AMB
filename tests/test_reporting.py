import csv
import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.reporting import compare_markdown, export_review, load_run_summary


def case_row(case_id="case-1", reference="salam", rubric=None):
    return {
        "id": case_id,
        "task": "translation",
        "language": "darija",
        "script": "arabic",
        "variety": "national",
        "region": None,
        "tags": ["everyday"],
        "difficulty": "easy",
        "source_type": "human",
        "review_status": "draft",
        "prompt": "Translate: peace",
        "reference": reference,
        "rubric": rubric or [],
        "checks": {"must_include": ["salam"], "reference_contains": True},
        "split": "dev",
    }


class ReportingTests(unittest.TestCase):
    def _write_run(self, tmp, rows, summary):
        run_dir = Path(tmp) / "run"
        run_dir.mkdir()
        (run_dir / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        (run_dir / "results.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        return run_dir

    def test_load_run_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(
                tmp,
                [],
                {"provider": "mock", "model": "mock-v1", "total": 0},
            )
            summary = load_run_summary(run_dir)
            self.assertEqual(summary["model"], "mock-v1")

    def test_compare_markdown(self):
        summaries = [
            {
                "provider": "openai",
                "model": "gemini",
                "total": 10,
                "pass": 7,
                "fail": 1,
                "manual": 2,
                "error": 0,
                "pass_rate": 0.875,
                "average_latency_ms": 120,
                "total_cost_usd": 0.01,
                "by_task": {
                    "translation": {"total": 10, "pass": 7, "fail": 1, "manual": 2, "error": 0}
                },
            },
            {
                "provider": "mock",
                "model": "mock",
                "total": 10,
                "pass": 5,
                "fail": 5,
                "manual": 0,
                "error": 0,
                "pass_rate": 0.5,
                "average_latency_ms": 1,
                "total_cost_usd": None,
                "by_task": {
                    "translation": {"total": 10, "pass": 5, "fail": 5, "manual": 0, "error": 0}
                },
            },
        ]
        text = compare_markdown(summaries, by="task", title="Baseline")
        self.assertIn("# Baseline", text)
        self.assertIn("openai/gemini", text)
        self.assertIn("87.5%", text)
        self.assertIn("7/8", text)

    def test_export_review_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(
                json.dumps(case_row(), ensure_ascii=False) + "\n", encoding="utf-8"
            )
            run_dir = self._write_run(
                tmp,
                [
                    {
                        "case_id": "case-1",
                        "model": "mock-v1",
                        "provider": "mock",
                        "output": "salam",
                        "latency_ms": 1.0,
                        "cost_usd": 0.0,
                        "score": {
                            "passed": True,
                            "manual_review_required": False,
                            "reasons": [],
                        },
                    }
                ],
                {"provider": "mock", "model": "mock-v1", "total": 1},
            )
            out = Path(tmp) / "review.csv"
            count = export_review(run_dir, out, dataset_path=dataset)
            self.assertEqual(count, 1)
            with out.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["case_id"], "case-1")
            self.assertEqual(rows[0]["model_output"], "salam")
            self.assertEqual(rows[0]["automatic_result"], "pass")
            self.assertEqual(rows[0]["human_score"], "")

    def test_export_review_handles_unicode_line_separators(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(json.dumps(case_row()) + "\n", encoding="utf-8")
            answer = "salam\u2028labas\u0085"
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "results.jsonl").write_text(
                json.dumps({"case_id": "case-1", "output": answer}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            out = Path(tmp) / "review.csv"
            self.assertEqual(export_review(run_dir, out, dataset_path=dataset), 1)
            with out.open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(next(csv.DictReader(handle))["model_output"], answer)

    def test_export_review_only_manual_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(
                json.dumps(case_row("case-1"), ensure_ascii=False)
                + "\n"
                + json.dumps(case_row("case-2", rubric=["natural"]), ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            run_dir = self._write_run(
                tmp,
                [
                    {
                        "case_id": "case-1",
                        "model": "mock-v1",
                        "provider": "mock",
                        "output": "salam",
                        "score": {"passed": True, "manual_review_required": False},
                    },
                    {
                        "case_id": "case-2",
                        "model": "mock-v1",
                        "provider": "mock",
                        "output": "salam",
                        "score": {"passed": None, "manual_review_required": True},
                    },
                ],
                {"provider": "mock", "model": "mock-v1", "total": 2},
            )
            out = Path(tmp) / "review.jsonl"
            count = export_review(
                run_dir,
                out,
                dataset_path=dataset,
                fmt="jsonl",
                only_manual=True,
            )
            self.assertEqual(count, 1)
            row = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(row["case_id"], "case-2")
            self.assertTrue(row["manual_review_required"])

    def test_export_review_labels_errors_and_includes_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(
                json.dumps(case_row("case-1"), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            run_dir = self._write_run(
                tmp,
                [
                    {
                        "case_id": "case-1",
                        "model": "mock-v1",
                        "provider": "openai",
                        "output": None,
                        "error": "ProviderError: HTTP 503 from https://example.com/v1",
                        "score": None,
                        "latency_ms": 12.0,
                        "cost_usd": None,
                    }
                ],
                {"provider": "openai", "model": "mock-v1", "total": 1, "error": 1},
            )
            out = Path(tmp) / "review.csv"
            count = export_review(run_dir, out, dataset_path=dataset)
            self.assertEqual(count, 1)
            with out.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["automatic_result"], "error")
            self.assertIn("HTTP 503", rows[0]["automatic_reasons"])
            self.assertEqual(rows[0]["manual_review_required"], "False")

    def test_compare_markdown_prefers_auto_pass_over_pass_fail(self):
        summaries = [
            {
                "provider": "mock",
                "model": "hybrid",
                "total": 36,
                "pass": 0,
                "fail": 4,
                "manual": 32,
                "error": 0,
                "auto_pass": 32,
                "auto_total": 36,
                "pass_rate": 0.8889,
                "by_task": {
                    "understanding": {
                        "total": 15,
                        "pass": 0,
                        "fail": 2,
                        "manual": 13,
                        "error": 0,
                        "auto_pass": 13,
                        "auto_total": 15,
                    }
                },
            }
        ]
        text = compare_markdown(summaries, by="task")
        self.assertIn("88.9%", text)
        self.assertIn("13/15", text)

    def test_export_review_csv_neutralizes_formulas(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(
                json.dumps(case_row("case-1", reference="=SUM(A1:A2)"), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            run_dir = self._write_run(
                tmp,
                [
                    {
                        "case_id": "case-1",
                        "model": "mock-v1",
                        "provider": "mock",
                        "output": "=CMD|' /C calc'!A0",
                        "score": {
                            "passed": False,
                            "manual_review_required": False,
                            "reasons": ["+bad", "-minus", "@at"],
                        },
                    }
                ],
                {"provider": "mock", "model": "mock-v1", "total": 1},
            )
            out_csv = Path(tmp) / "review.csv"
            export_review(run_dir, out_csv, dataset_path=dataset, fmt="csv")
            with out_csv.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["reference"], "'=SUM(A1:A2)")
            self.assertEqual(row["model_output"], "'=CMD|' /C calc'!A0")
            self.assertTrue(row["automatic_reasons"].startswith("'+bad"))

            # JSONL export is not mutated with leading apostrophes.
            out_jsonl = Path(tmp) / "review.jsonl"
            export_review(run_dir, out_jsonl, dataset_path=dataset, fmt="jsonl")
            jrow = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(jrow["model_output"], "=CMD|' /C calc'!A0")


if __name__ == "__main__":
    unittest.main()

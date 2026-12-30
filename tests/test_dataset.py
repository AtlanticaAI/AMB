import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.cli import main
from atlantica_amb.dataset import DatasetError, check_manifest, dataset_sha256, filter_cases, load_cases
from atlantica_amb.scoring import score_case

PUBLIC = Path(__file__).resolve().parents[1] / "data" / "amb-v0.1-public.jsonl"


def make_case(case_id, **overrides):
    raw = {
        "id": case_id,
        "task": "translation",
        "language": "darija",
        "script": "arabic",
        "prompt": "Translate: hello",
        "reference": "salam",
        "checks": {"must_include": ["salam"], "min_similarity": 0.5},
    }
    raw.update(overrides)
    return raw


class DatasetTests(unittest.TestCase):
    def _write(self, directory, rows):
        path = Path(directory) / "cases.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def test_load_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [make_case("a"), make_case("b")])
            cases = load_cases(path)
            self.assertEqual([case.id for case in cases], ["a", "b"])

    def test_duplicate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [make_case("a"), make_case("a")])
            with self.assertRaises(DatasetError):
                load_cases(path)

    def test_invalid_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text('{"id": "a"}\nnot json\n', encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_cases(path)

    def test_empty_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text("\n", encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_cases(path)

    def test_filter_by_task_language_and_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                [
                    make_case("a"),
                    make_case("b", task="culture"),
                    make_case("c", language="tamazight"),
                ],
            )
            cases = load_cases(path)
            self.assertEqual([c.id for c in filter_cases(cases, task="culture")], ["b"])
            self.assertEqual(
                [c.id for c in filter_cases(cases, language="tamazight")], ["c"]
            )
            self.assertEqual([c.id for c in filter_cases(cases, limit=2)], ["a", "b"])

    def test_limit_must_be_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [make_case("a")])
            with self.assertRaises(ValueError):
                filter_cases(load_cases(path), limit=0)

    def test_manifest_hash_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [make_case("a")])
            self.assertIsNone(check_manifest(path))
            manifest = Path(tmp) / "MANIFEST.json"
            content = {"cases_file": path.name, "version": "9", "sha256": dataset_sha256(path)}
            manifest.write_text(json.dumps(content), encoding="utf-8")
            self.assertEqual(check_manifest(path), "9")
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaises(DatasetError):
                check_manifest(path)


class PublicDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.id: case for case in load_cases(PUBLIC)}

    def assert_checks(self, case_id, answer, expected=True):
        with self.subTest(case=case_id, answer=answer):
            checks = score_case(self.cases[case_id], answer).checks
            self.assertEqual(all(checks.values()), expected, checks)

    def test_every_reference_passes_its_own_checks(self):
        for case in self.cases.values():
            if case.reference and case.checks.has_automatic_check():
                self.assert_checks(case.id, case.reference)

    def test_valid_spelling_variants_pass(self):
        for case_id, answer in (
            ("darija-translation-001", "بغيت نمشي لدار."),
            ("darija-translation-002", "بشحال هدا؟"),
            ("darija-translation-002", "بْشْحال هادا؟"),
            ("darija-translation-005", "عفاك هضر بشوية، مازال كنتعلم."),
            ("darija-transliteration-003", "عافاك، عطيني الما و الخبز."),
            ("tamazight-translation-001", "ⵜⴰⵏⴻⵎⵎⵉⵔⵜ / tanmmirt / تانميرت"),
            ("tamazight-understanding-001", "Bread. aghrum, أغروم"),
            ("tamazight-understanding-001", "Bread. aɣrum, أغروم"),
            ("tamazight-translation-004", "ⵜⵉⴳⵎⵎⵉ ⵉⵏⵓ"),
        ):
            self.assert_checks(case_id, answer)

    def test_wrong_answers_still_fail(self):
        for case_id, answer in (
            ("darija-translation-001", "بغيت نمشي للسوق."),
            ("darija-translation-002", "فين هادا؟"),
            ("tamazight-understanding-001", "Water. aman, أمان"),
            ("tamazight-translation-004", "ⵜⴰⴷⴷⴰⵔⵜ ⵏⵏⴽ"),
        ):
            self.assert_checks(case_id, answer, expected=False)

    def test_ai_only_reviews_are_disclosed(self):
        for case in self.cases.values():
            by_ai = case.metadata.get("review_method") == "gemini"
            self.assertEqual(case.review_status.value, "ai_reviewed" if by_ai else "reviewed")
        manifest = json.loads((PUBLIC.parent / "MANIFEST.json").read_text(encoding="utf-8"))
        statuses = [case.review_status.value for case in self.cases.values()]
        self.assertEqual(manifest["review"]["ai_reviewed"], statuses.count("ai_reviewed"))
        self.assertEqual(manifest["review"]["team_reviewed"], statuses.count("reviewed"))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["validate", str(PUBLIC)]), 0)
        self.assertIn("sha256 matches", out.getvalue())
        self.assertIn("30 cases were reviewed only by an AI model", out.getvalue())
        self.assertIn("48 cases have no recorded native-speaker review", out.getvalue())

    def test_tamazight_v02_manifest_is_verified(self):
        tamazight_public = PUBLIC.parent / "amb-tamazight-v0.2-public.jsonl"
        self.assertEqual(check_manifest(tamazight_public), "0.2.0-public")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["validate", str(tamazight_public)]), 0)
        self.assertIn("sha256 matches", out.getvalue())
        self.assertIn("0.2.0-public", out.getvalue())


if __name__ == "__main__":
    unittest.main()

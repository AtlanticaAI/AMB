import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.dataset import DatasetError, filter_cases, load_cases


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


if __name__ == "__main__":
    unittest.main()

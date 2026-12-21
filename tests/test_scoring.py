import unittest

from atlantica_amb.schema import EvalCase
from atlantica_amb.scoring import normalize, score_case


def make_case(**overrides):
    raw = {
        "id": "score-1",
        "task": "translation",
        "language": "darija",
        "script": "arabic",
        "prompt": "Translate: I want to go home.",
        "reference": "بغيت نمشي للدار.",
        "checks": {"must_include": ["بغيت"], "min_similarity": 0.4},
    }
    raw.update(overrides)
    return EvalCase.from_dict(raw)


class ScoringTests(unittest.TestCase):
    def test_normalize_removes_punctuation_and_case(self):
        self.assertEqual(normalize("  Hello,   WORLD! "), "hello world")
        self.assertEqual(normalize("بغيت نمشي للدار."), "بغيت نمشي للدار")

    def test_normalize_ignores_optional_arabic_diacritics(self):
        self.assertEqual(normalize("نحدّث"), normalize("نحدث"))
        self.assertEqual(normalize("كَتَبَ"), normalize("كتب"))

    def test_must_include_passes(self):
        score = score_case(make_case(), "بغيت نمشي للدار.")
        self.assertTrue(score.passed)
        self.assertTrue(score.checks["must_include:بغيت"])
        self.assertFalse(score.manual_review_required)

    def test_missing_required_text_fails(self):
        score = score_case(make_case(), "نمشي للدار.")
        self.assertFalse(score.passed)
        self.assertIn("missing required text", score.reasons[0])

    def test_forbidden_text_fails(self):
        case = make_case(
            checks={
                "must_include": ["بغيت"],
                "must_not_include": ["مستحيل"],
                "min_similarity": 0.3,
            }
        )
        score = score_case(case, "بغيت نمشي للدار، مستحيل.")
        self.assertFalse(score.passed)
        self.assertFalse(score.checks["must_not_include:مستحيل"])

    def test_similarity_threshold_fails(self):
        case = make_case(
            reference="بغيت نمشي للدار.",
            checks={"must_include": [], "min_similarity": 0.95},
        )
        score = score_case(case, "شي حاجة أخرى تماما")
        self.assertFalse(score.passed)
        self.assertIsNotNone(score.similarity)
        self.assertFalse(score.checks["min_similarity"])
        self.assertTrue(any("below threshold" in reason for reason in score.reasons))

    def test_min_similarity_only_auto_passes(self):
        case = make_case(
            reference="بغيت نمشي للدار.",
            checks={"must_include": [], "min_similarity": 0.8},
            rubric=[],
        )
        score = score_case(case, "بغيت نمشي للدار.")
        self.assertTrue(score.passed)
        self.assertTrue(score.checks["min_similarity"])
        self.assertFalse(score.manual_review_required)

    def test_rubric_requires_manual_review(self):
        case = make_case(rubric=["Natural Darija", "Friendly tone"])
        score = score_case(case, "بغيت نمشي للدار.")
        self.assertIsNone(score.passed)
        self.assertTrue(score.manual_review_required)

    def test_reference_without_threshold_requires_manual_review(self):
        case = make_case(checks={"must_include": []})
        score = score_case(case, "بغيت نمشي للدار.")
        self.assertIsNone(score.passed)
        self.assertTrue(score.manual_review_required)
        self.assertIsNotNone(score.similarity)

    def test_reference_contains_accepts_verbose_answers(self):
        case = make_case(
            checks={"must_include": ["بغيت"], "reference_contains": True}
        )
        score = score_case(
            case,
            "The natural translation is بغيت نمشي للدار. "
            "You can also say باغي نمشي للدار.",
        )
        self.assertTrue(score.passed)
        self.assertTrue(score.checks["reference_contains"])

    def test_reference_contains_fails_when_missing(self):
        case = make_case(checks={"reference_contains": True})
        score = score_case(case, "باغي نمشي للدار.")
        self.assertFalse(score.passed)
        self.assertFalse(score.checks["reference_contains"])

    def test_empty_output_fails(self):
        score = score_case(make_case(), "   ")
        self.assertFalse(score.passed)
        self.assertIn("empty output", score.reasons)


if __name__ == "__main__":
    unittest.main()

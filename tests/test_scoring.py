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

    def test_require_scripts_enforces_arabic_latin_tifinagh(self):
        case = make_case(
            language="tamazight",
            script="mixed",
            reference="أزول / azul / ⴰⵣⵓⵍ",
            checks={
                "require_scripts": ["arabic", "latin", "tifinagh"],
                "must_include": ["azul"],
                "tamazight_tolerant": True,
            },
        )
        ok_score = score_case(case, "أزول (azul) — ⴰⵣⵓⵍ")
        self.assertTrue(ok_score.passed)
        self.assertTrue(ok_score.checks["require_script:arabic"])
        self.assertTrue(ok_score.checks["require_script:latin"])
        self.assertTrue(ok_score.checks["require_script:tifinagh"])

        missing_arabic = score_case(case, "azul — ⴰⵣⵓⵍ")
        self.assertFalse(missing_arabic.passed)
        self.assertFalse(missing_arabic.checks["require_script:arabic"])

    def test_forbid_scripts_rejects_disallowed_script(self):
        case = make_case(
            language="tamazight",
            script="latin",
            reference="mamec tellid",
            checks={
                "require_scripts": ["latin"],
                "forbid_scripts": ["tifinagh"],
                "must_include": ["mamec"],
                "tamazight_tolerant": True,
            },
        )
        self.assertTrue(score_case(case, "Mamech tellid?").passed)
        self.assertFalse(score_case(case, "Mamech tellid? ⵎⴰⵎⵛ ⵜⵍⵍⵉⴷ").passed)

    def test_tamazight_tolerant_matches_everyday_spelling_variants(self):
        case = make_case(
            language="tamazight",
            script="latin",
            variety="tachelhit",
            reference="riɣ aman",
            checks={
                "must_include": ["riɣ", "aman"],
                "tamazight_tolerant": True,
            },
        )
        self.assertTrue(score_case(case, "Righ aman 3afak.").passed)
        self.assertFalse(score_case(case, "Xsegh lqahwa.").passed)

    def test_tamazight_tolerant_matches_arabic_script_variants(self):
        case = make_case(
            language="tamazight",
            script="arabic",
            variety="standard_amazigh",
            reference="أرگاز",
            checks={
                "require_scripts": ["arabic"],
                "must_include": ["أرگاز"],
                "tamazight_tolerant": True,
            },
        )
        self.assertTrue(score_case(case, "ارڭاز").passed)
        self.assertTrue(score_case(case, "أركاز").passed)

    def test_tatweel_does_not_split_words(self):
        self.assertEqual(normalize("ســـلام"), "سلام")
        self.assertEqual(normalize("بغــــيت"), "بغيت")
        score = score_case(make_case(), "بغــــيت نمشي للدار.")
        self.assertTrue(score.checks["must_include:بغيت"])

    def test_has_script_recognizes_moroccan_arabic_and_ipa_latin(self):
        from atlantica_amb.scoring import has_script

        self.assertTrue(has_script("ݣ", "arabic"))
        self.assertTrue(has_script("ɣ", "latin"))
        self.assertTrue(has_script("ɛ", "latin"))
        self.assertTrue(has_script("ʕ", "latin"))
        self.assertFalse(has_script("ݣ", "latin"))
        self.assertFalse(has_script("ɣ", "arabic"))

    def test_normalize_tamazight_preserves_gh_vs_g_and_numbers(self):
        from atlantica_amb.scoring import normalize_tamazight

        self.assertEqual(normalize_tamazight("gh"), normalize_tamazight("ɣ"))
        self.assertNotEqual(normalize_tamazight("gh"), normalize_tamazight("g"))
        self.assertEqual(normalize_tamazight("1912"), "1912")
        self.assertEqual(normalize_tamazight("2000"), "2000")
        self.assertEqual(normalize_tamazight("7na"), "hna")
        self.assertEqual(normalize_tamazight("ta9raft"), "taqraft")
        self.assertEqual(normalize_tamazight("5oya"), "xuya")

    def test_term_matching_is_word_anchored(self):
        case_include = make_case(
            language="darija",
            script="latin",
            reference="no",
            checks={"must_include": ["no"]},
        )
        self.assertFalse(score_case(case_include, "I know the answer").passed)
        self.assertTrue(score_case(case_include, "No, I do not agree").passed)

        case_forbid = make_case(
            language="darija",
            script="latin",
            reference="award",
            checks={"must_include": ["award"], "must_not_include": ["war"]},
        )
        self.assertTrue(score_case(case_forbid, "She won the award").passed)
        self.assertFalse(score_case(case_forbid, "She won the war award").passed)

        # Morphology still allowed on must_include (Arabic proclitics & English inflections)
        case_morph = make_case(
            checks={"must_include": ["دار"]},
        )
        self.assertTrue(score_case(case_morph, "والدار كبيرة").checks["must_include:دار"])


if __name__ == "__main__":
    unittest.main()

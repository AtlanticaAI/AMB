import unittest

from atlantica_amb.schema import EvalCase, ValidationError


def base_case(**overrides):
    raw = {
        "id": "test-1",
        "task": "translation",
        "language": "darija",
        "script": "arabic",
        "prompt": "Translate: hello",
        "reference": "salam",
        "checks": {"must_include": ["salam"], "min_similarity": 0.5},
    }
    raw.update(overrides)
    return raw


class SchemaTests(unittest.TestCase):
    def test_valid_case(self):
        case = EvalCase.from_dict(base_case())
        case.validate()
        self.assertEqual(case.id, "test-1")
        self.assertEqual(case.task.value, "translation")
        self.assertEqual(case.script.value, "arabic")
        self.assertEqual(case.split.value, "dev")

    def test_missing_prompt_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(prompt=""))

    def test_unknown_task_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(task="poetry"))

    def test_unknown_script_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(script="cuneiform"))

    def test_min_similarity_requires_reference(self):
        case = EvalCase.from_dict(
            base_case(reference=None, checks={"must_include": ["salam"], "min_similarity": 0.5})
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_reference_contains_requires_reference(self):
        case = EvalCase.from_dict(
            base_case(reference=None, checks={"reference_contains": True})
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_case_needs_some_scoring_information(self):
        case = EvalCase.from_dict(
            base_case(reference=None, checks={}, rubric=[])
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_weight_must_be_positive(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(weight=0))

    def test_bool_weight_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(weight=True))

    def test_to_dict_round_trip(self):
        case = EvalCase.from_dict(base_case())
        again = EvalCase.from_dict(case.to_dict())
        self.assertEqual(case.to_dict(), again.to_dict())

    def test_metadata_defaults(self):
        case = EvalCase.from_dict(base_case())
        self.assertEqual(case.variety.value, "unknown")
        self.assertEqual(case.difficulty.value, "medium")
        self.assertEqual(case.source_type.value, "human")
        self.assertEqual(case.review_status.value, "draft")
        self.assertIsNone(case.region)
        self.assertEqual(case.tags, [])

    def test_full_metadata(self):
        case = EvalCase.from_dict(
            base_case(
                variety="casablanca",
                region="Casablanca-Settat",
                tags=["customer_support", "code_switching"],
                difficulty="hard",
                source_type="human",
                review_status="reviewed",
                reviewer="Atlantica Team",
                reviewed_at="2026-11-20",
            )
        )
        case.validate()
        self.assertEqual(case.variety.value, "casablanca")
        self.assertEqual(case.region, "Casablanca-Settat")
        self.assertEqual(case.tags, ["customer_support", "code_switching"])
        self.assertEqual(case.difficulty.value, "hard")
        self.assertEqual(case.review_status.value, "reviewed")
        self.assertEqual(case.reviewer, "Atlantica Team")

    def test_reviewed_requires_reviewer(self):
        case = EvalCase.from_dict(
            base_case(review_status="reviewed", reviewed_at="2026-11-20")
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_reviewed_requires_date(self):
        case = EvalCase.from_dict(
            base_case(review_status="reviewed", reviewer="Atlantica Team")
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_reviewed_date_must_be_iso(self):
        case = EvalCase.from_dict(
            base_case(
                review_status="reviewed",
                reviewer="Atlantica Team",
                reviewed_at="20/11/2026",
            )
        )
        with self.assertRaises(ValidationError):
            case.validate()

    def test_unknown_variety_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvalCase.from_dict(base_case(variety="atlantis"))

    def test_legacy_metadata_review_status(self):
        case = EvalCase.from_dict(base_case(metadata={"review_status": "draft"}))
        self.assertEqual(case.review_status.value, "draft")

    def test_invalid_regex_rejected_at_validate(self):
        valid = EvalCase.from_dict(base_case(checks={"regex": [r"\bsalam\b"]}))
        valid.validate()
        invalid = EvalCase.from_dict(base_case(checks={"regex": ["[unclosed"]}))
        with self.assertRaisesRegex(ValidationError, "invalid regex"):
            invalid.validate()


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.model_config import load_model_configs


class ModelConfigTests(unittest.TestCase):
    def test_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text(
                json.dumps(
                    {
                        "models": {
                            "test-model": {
                                "provider": "openai",
                                "model": "provider/model",
                                "base_url": "https://example.com/v1",
                                "api_key_env": "TEST_KEY",
                                "temperature": 0.0,
                                "max_tokens": 128,
                                "prompt_usd_per_million": 1.0,
                                "completion_usd_per_million": 2.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            configs = load_model_configs(path)
            self.assertIn("test-model", configs)
            config = configs["test-model"]
            self.assertEqual(config.provider, "openai")
            self.assertEqual(config.model, "provider/model")
            self.assertEqual(config.base_url, "https://example.com/v1")
            self.assertEqual(config.max_tokens, 128)
            self.assertEqual(config.prompt_usd_per_million, 1.0)
            self.assertEqual(config.completion_usd_per_million, 2.0)

    def test_missing_models_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_configs(path)

    def test_missing_provider_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text(
                json.dumps({"models": {"bad": {"model": "x"}}}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_model_configs(path)

    def test_bundled_config_contains_public_presets(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "models.json"
        configs = load_model_configs(path)
        self.assertIn("atlantica-1.0", configs)
        self.assertIn("local-vllm", configs)
        self.assertEqual(configs["atlantica-1.0"].base_url, "https://api.atlantica.ma/v1")
        self.assertEqual(configs["atlantica-1.0"].api_key_env, "ATLANTICA_API_KEY")


if __name__ == "__main__":
    unittest.main()

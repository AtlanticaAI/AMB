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
        self.assertIn("atlantica-flash-1.0", configs)
        self.assertEqual(configs["atlantica-flash-1.0"].model, "atlantica-flash-1.0")
        self.assertIn("local-vllm", configs)
        self.assertIn("jais-3-mova", configs)
        self.assertIn("atlas-chat-9b", configs)
        self.assertIn("qwen-27b", configs)
        self.assertEqual(configs["atlantica-1.0"].base_url, "https://api.atlantica.ma/v1")
        self.assertEqual(configs["atlantica-1.0"].api_key_env, "ATLANTICA_API_KEY")
        self.assertEqual(configs["jais-3-mova"].model, "inception42/Jais-3-MoVA-36B-A4B")
        self.assertEqual(configs["qwen-27b"].model, "Qwen/Qwen3.8-27B")
        self.assertTrue(configs["atlas-chat-9b"].merge_system)

    def test_cli_model_config_overrides_and_relative_config_resolution(self):
        import os
        from unittest import mock

        from atlantica_amb.cli import _make_provider, build_parser

        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                args = parser.parse_args(
                    [
                        "run",
                        "dummy.jsonl",
                        "--model-config",
                        "atlas-chat-9b",
                        "--out",
                        tmp,
                        "--temperature",
                        "0.3",
                        "--max-tokens",
                        "256",
                        "--timeout",
                        "15",
                        "--no-merge-system",
                        "--extra-body",
                        '{"seed": 42}',
                    ]
                )
                with mock.patch.dict(os.environ, {"LOCAL_VLLM_API_KEY": "test-key"}):
                    provider = _make_provider(args)
            finally:
                os.chdir(cwd)
        self.assertEqual(provider.model, "MBZUAI-Paris/Atlas-Chat-9B")
        self.assertEqual(provider.temperature, 0.3)
        self.assertEqual(provider.max_tokens, 256)
        self.assertEqual(provider.timeout, 15.0)
        self.assertFalse(provider.merge_system)
        self.assertEqual(provider.extra_body, {"seed": 42})

    def test_cli_model_config_inherits_merge_system_when_not_overridden(self):
        import os
        from unittest import mock

        from atlantica_amb.cli import _make_provider, build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["run", "dummy.jsonl", "--model-config", "atlas-chat-9b", "--out", "/tmp/out"]
        )
        with mock.patch.dict(os.environ, {"LOCAL_VLLM_API_KEY": "test-key"}):
            provider = _make_provider(args)
        self.assertTrue(provider.merge_system)
        self.assertEqual(provider.max_tokens, 768)


if __name__ == "__main__":
    unittest.main()

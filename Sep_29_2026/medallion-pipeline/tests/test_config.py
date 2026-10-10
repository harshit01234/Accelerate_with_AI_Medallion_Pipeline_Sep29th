"""Configuration checks using temporary project folders and dummy keys."""

import os
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config_path = self.root / "core" / "config.py"
        self.config_path.parent.mkdir()
        source = Path(__file__).resolve().parents[1] / "core" / "config.py"
        shutil.copyfile(source, self.config_path)

    def load_config(self, environment=None):
        with patch.dict(os.environ, environment or {}, clear=True):
            return runpy.run_path(str(self.config_path))

    def test_defaults(self):
        config = self.load_config()
        defaults = {
            "LLM_PROVIDER": "anthropic",
            "ANTHROPIC_MODEL": "claude-haiku-4-5-20251001",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "GROQ_MODEL": "llama-3.3-70b-versatile",
            "OPENAI_MODEL": "gpt-4o-mini",
            "GITHUB_MODEL": "openai/gpt-4.1-mini",
            "GITHUB_BASE_URL": "https://models.inference.ai.azure.com",
        }
        for name, value in defaults.items():
            self.assertEqual(config[name], value)
        for name in (
            "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY",
            "OPENAI_API_KEY", "GITHUB_TOKEN",
        ):
            self.assertEqual(config[name], "")
        self.assertNotIn("EMBEDDING_MODEL", config)

    def test_paths_and_repeat_loading(self):
        paths = {
            "BASE_DIR": ".", "DATA_DIR": "data",
            "LANDING_DIR": "data/landing", "PROFILES_DIR": "data/profiles",
            "STTM_DIR": "data/sttm", "BRONZE_DIR": "data/bronze_layer",
            "SILVER_DIR": "data/silver_layer", "GOLD_DIR": "data/gold_layer",
            "REPORTS_DIR": "reports", "AUDIT_DIR": "audit_logs",
            "CHROMA_DIR": ".chroma",
        }
        for _ in range(2):
            config = self.load_config()
            for name, relative in paths.items():
                with self.subTest(name=name):
                    self.assertIsInstance(config[name], Path)
                    self.assertEqual(config[name], self.root / relative)
                    self.assertTrue(config[name].is_dir())

    def test_provider_precedence(self):
        providers = [
            ("anthropic", "ANTHROPIC_API_KEY"), ("github", "GITHUB_TOKEN"),
            ("openai", "OPENAI_API_KEY"), ("groq", "GROQ_API_KEY"),
            ("gemini", "GOOGLE_API_KEY"),
        ]
        for index, (provider, _) in enumerate(providers):
            with self.subTest(provider=provider):
                environment = dict.fromkeys(
                    (key for _, key in providers[index:]), "dummy-key"
                )
                self.assertEqual(self.load_config(environment)["LLM_PROVIDER"], provider)

    def test_explicit_provider_wins(self):
        config = self.load_config({
            "LLM_PROVIDER": " GROQ ", "ANTHROPIC_API_KEY": "dummy-key",
        })
        self.assertEqual(config["LLM_PROVIDER"], "groq")

    def test_blank_values_allow_detection(self):
        config = self.load_config({
            "LLM_PROVIDER": " ", "ANTHROPIC_API_KEY": " ",
            "GITHUB_TOKEN": "", "GOOGLE_API_KEY": "dummy-key",
        })
        self.assertEqual(config["LLM_PROVIDER"], "gemini")

    def test_dotenv_loading_and_model_overrides(self):
        models = (
            "ANTHROPIC_MODEL", "GEMINI_MODEL", "GROQ_MODEL",
            "OPENAI_MODEL", "GITHUB_MODEL",
        )
        settings = {name: "custom-" + name.lower() for name in models}
        settings.update(LLM_PROVIDER="github", GITHUB_TOKEN="dummy-token")
        (self.root / ".env").write_text(
            "\n".join(f"{name}={value}" for name, value in settings.items()),
            encoding="utf-8",
        )
        config = self.load_config()
        for name, value in settings.items():
            self.assertEqual(config[name], value)
        environment = dict.fromkeys(models, "environment-override")
        environment["LLM_PROVIDER"] = "openai"
        config = self.load_config(environment)
        for name, value in environment.items():
            self.assertEqual(config[name], value)
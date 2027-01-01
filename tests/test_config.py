import json
import os
import tempfile
import unittest

from mlx_client.config import (
    ALLOWED_EFFORTS,
    DEFAULT_PARAMS,
    AppConfig,
    ConfigError,
    filter_params,
    load_config,
    load_params,
    normalize_base_url,
    reasoning_kwargs,
)


class BaseUrlTests(unittest.TestCase):
    def test_legacy_completions_url(self):
        self.assertEqual(
            normalize_base_url("http://10.10.10.88:8080/v1/completions"),
            "http://10.10.10.88:8080/v1",
        )

    def test_chat_completions_url(self):
        self.assertEqual(
            normalize_base_url("http://host:8080/v1/chat/completions/"),
            "http://host:8080/v1",
        )

    def test_bare_host_gets_v1(self):
        self.assertEqual(normalize_base_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080/v1")
        self.assertEqual(normalize_base_url("https://example.com/"), "https://example.com/v1")

    def test_invalid_url(self):
        for bad in ("", "   ", "ftp://x", "not-a-url", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    normalize_base_url(bad)  # type: ignore[arg-type]


class ReasoningKwargsTests(unittest.TestCase):
    def test_default_keeps_raw_copy(self):
        raw = {"foo": [1, 2], "reasoning_effort": "high"}
        result = reasoning_kwargs(raw, "default")
        self.assertEqual(result, raw)
        self.assertIsNot(result, raw)
        result["foo"].append(3)
        self.assertEqual(raw["foo"], [1, 2])

    def test_off_uses_enable_thinking_false(self):
        self.assertEqual(
            reasoning_kwargs({"reasoning_effort": "high", "x": 1}, "off"),
            {"enable_thinking": False, "x": 1},
        )

    def test_presets(self):
        for level in ("low", "high", "xhigh"):
            with self.subTest(level=level):
                self.assertEqual(
                    reasoning_kwargs({}, level),
                    {"enable_thinking": True, "reasoning_effort": level},
                )

    def test_invalid_effort(self):
        for effort in ("medium", "ON", ""):
            with self.assertRaises(ConfigError):
                reasoning_kwargs({}, effort)
        self.assertEqual(ALLOWED_EFFORTS, ("default", "off", "low", "high", "xhigh"))

    def test_invalid_raw_type(self):
        with self.assertRaises(ConfigError):
            reasoning_kwargs(["x"], "default")  # type: ignore[arg-type]


class ConfigLoadingTests(unittest.TestCase):
    def _write(self, directory, name, data):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        return path

    def test_none_returns_defaults(self):
        cfg, notes = load_config(None)
        self.assertEqual(cfg, AppConfig())
        self.assertEqual(notes, [])

    def test_new_format_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                "config.json",
                {
                    "base_url": "http://10.0.0.1:8080",
                    "model": "mlx-community/Qwen4-35B-A3B-4bit",
                    "system_prompt": "You are helpful.",
                    "user_name": "Alice",
                    "assistant_name": "Qwen",
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"custom": 1},
                    "font_size": 16,
                    "connect_timeout": 2,
                    "read_timeout": 30,
                },
            )
            cfg, notes = load_config(path)
        self.assertEqual(notes, [])
        self.assertEqual(cfg.base_url, "http://10.0.0.1:8080/v1")
        self.assertEqual(cfg.endpoint, "http://10.0.0.1:8080/v1/chat/completions")
        self.assertEqual(cfg.model, "mlx-community/Qwen4-35B-A3B-4bit")
        self.assertEqual(cfg.user_name, "Alice")
        self.assertEqual(cfg.assistant_name, "Qwen")
        self.assertEqual(cfg.reasoning_effort, "high")
        self.assertEqual(cfg.chat_template_kwargs, {"custom": 1})
        self.assertEqual(cfg.font_size, 16)
        self.assertEqual(cfg.connect_timeout, 2.0)
        self.assertEqual(cfg.read_timeout, 30.0)
        self.assertIsNone(cfg.api_key)

    def test_legacy_config_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                "old.config.txt",
                {
                    "char": "Assistant",
                    "user": "User",
                    "system_sequence": "Write the next reply.",
                    "stop_sequence": "<|end|>",
                    "last_output_prefix": "<|Assistant|>",
                    "chat_template": "{{ messages }}",
                    "server_address": "http://10.10.10.88:8080/v1/completions",
                    "global_chat_history": "",
                },
            )
            cfg, notes = load_config(path)
        self.assertEqual(cfg.base_url, "http://10.10.10.88:8080/v1")
        self.assertEqual(cfg.system_prompt, "Write the next reply.")
        self.assertEqual(cfg.user_name, "User")
        self.assertEqual(cfg.assistant_name, "Assistant")
        self.assertEqual(len(notes), 1)
        self.assertIn("旧版配置", notes[0])

    def test_missing_and_invalid_config(self):
        with self.assertRaises(ConfigError):
            load_config("/nonexistent/config.json")
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            with self.assertRaises(ConfigError):
                load_config(bad)
            path = self._write(tmp, "c.json", {"base_url": "http://x:1/v1", "reasoning_effort": "bogus"})
            with self.assertRaises(ConfigError):
                load_config(path)


class ParamsTests(unittest.TestCase):
    def test_filter_legacy_params(self):
        raw = {
            "max_tokens": 4096,
            "temperature": 0.6,
            "top_k": 40,
            "seed": -1,
            "stream": True,
            "add_bos_token": True,
            "grammar": "",
            "none_value": None,
        }
        params, ignored = filter_params(raw)
        self.assertEqual(params, {"max_tokens": 4096, "temperature": 0.6, "top_k": 40})
        self.assertNotIn("seed", params)
        self.assertIn("stream", ignored)
        self.assertIn("add_bos_token", ignored)

    def test_positive_seed_kept(self):
        params, ignored = filter_params({"seed": 42})
        self.assertEqual(params, {"seed": 42})
        self.assertEqual(ignored, [])

    def test_load_legacy_params_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.param.txt")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "max_tokens": 16384,
                        "temperature": 0.6,
                        "seed": -1,
                        "stream": True,
                        "mirostat": 0,
                        "top_p": 0.6,
                    },
                    fh,
                )
            params, notes = load_params(path)
        self.assertEqual(params, {"max_tokens": 16384, "temperature": 0.6, "top_p": 0.6})
        self.assertEqual(len(notes), 1)
        self.assertIn("已忽略", notes[0])

    def test_load_params_none_and_invalid(self):
        params, notes = load_params(None)
        self.assertEqual(params, DEFAULT_PARAMS)
        self.assertIsNot(params, DEFAULT_PARAMS)
        self.assertEqual(notes, [])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"max_tokens": 0}, fh)
            with self.assertRaises(ConfigError):
                load_params(path)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"seed": 1.5}, fh)
            with self.assertRaises(ConfigError):
                load_params(path)


if __name__ == "__main__":
    unittest.main()

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mlx_client.main import main
from mlx_client.images import Attachment
from tests.fake_server import FakeServer

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRY = str(REPO_ROOT / "mlx_lm_client.py")


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return path


def make_png(path, color=(30, 60, 90), size=(4, 4)):
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def run_main(argv):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class MainOneShotTests(unittest.TestCase):
    def test_one_shot_with_image_overrides_and_no_tkinter_import(self):
        spec = {
            "kind": "sse",
            "reasoning": ["look "],
            "content": ["A blue square."],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 4,
                "total_tokens": 204,
                "prompt_tokens_details": {"cached_tokens": 150},
            },
        }
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"),
                {
                    "base_url": server.base_url,
                    "model": "Qwen4-test",
                    "api_key": "secret-token",
                    "system_prompt": "Be brief.",
                    "user_name": "Tester",
                    "assistant_name": "Qwen",
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"extra": 1},
                },
            )
            params = write_json(
                os.path.join(tmp, "params.json"),
                {
                    "max_tokens": 64,
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "stream": True,
                    "seed": -1,
                    "bogus_legacy": 1,
                },
            )
            img = make_png(os.path.join(tmp, "blue.png"))
            expected_image_url = Attachment.from_path(img).data_url

            script = (
                "import sys\n"
                "from mlx_client.main import main\n"
                "code = main(sys.argv[1:])\n"
                "print('TKINTER_IMPORTED=%s' % ('tkinter' in sys.modules))\n"
                "print('GUI_IMPORTED=%s' % ('mlx_client.gui' in sys.modules))\n"
                "raise SystemExit(code)\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    "--config_file",
                    cfg,
                    "--param_file",
                    params,
                    "--prompt",
                    "What is this?",
                    "--image",
                    img,
                    "--no_save_history",
                ],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=30,
            )
            # Running from a temp cwd with --no_save_history creates no files.
            leftovers = [p for p in os.listdir(tmp) if p.startswith("history-")]
            self.assertEqual(leftovers, [])
            req = server.requests[0]

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("A blue square.", proc.stdout)
        self.assertIn("TKINTER_IMPORTED=False", proc.stdout)
        self.assertIn("GUI_IMPORTED=False", proc.stdout)
        self.assertIn("cached 150/200 (75.0%)", proc.stderr)
        self.assertIn("参数", proc.stderr)  # legacy param note
        self.assertIn("已忽略", proc.stderr)

        body = req["body"]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer secret-token")
        self.assertEqual(body["model"], "Qwen4-test")
        self.assertEqual(
            body["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "high", "extra": 1},
        )
        self.assertEqual(body["max_tokens"], 64)
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["top_p"], 0.9)
        self.assertEqual(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertNotIn("bogus_legacy", body)
        self.assertNotIn("seed", body)
        messages = body["messages"]
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": expected_image_url
                            },
                        },
                        {"type": "text", "text": "What is this?"},
                    ],
                },
            ],
        )

    def test_off_preset_overrides_conflicting_kwargs(self):
        spec = {"kind": "sse", "content": ["ok"], "usage": None}
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"),
                {
                    "base_url": server.base_url + "/chat/completions",
                    "reasoning_effort": "off",
                    "chat_template_kwargs": {"reasoning_effort": "high", "foo": 2},
                },
            )
            code, out, err = run_main(
                [
                    "--config_file",
                    cfg,
                    "--prompt",
                    "hi",
                    "--no_save_history",
                ]
            )
            req = server.requests[0]
        self.assertEqual(code, 0, msg=err)
        self.assertIn("ok", out)
        self.assertEqual(req["body"]["chat_template_kwargs"], {"enable_thinking": False, "foo": 2})
        self.assertEqual(req["path"], "/v1/chat/completions")

    def test_legacy_config_and_params_out_of_process(self):
        spec = {"kind": "sse", "content": ["legacy ok"], "usage": None}
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            old_cfg = write_json(
                os.path.join(tmp, "legacy.config.txt"),
                {
                    "char": "Bot",
                    "user": "Human",
                    "system_sequence": "Old system prompt",
                    "stop_sequence": "<|end|>",
                    "last_output_prefix": "<|A|>",
                    "chat_template": "{{ }}",
                    "server_address": server.base_url + "/completions",
                },
            )
            old_params = write_json(
                os.path.join(tmp, "legacy.param.txt"),
                {
                    "max_tokens": 128,
                    "temperature": 0.6,
                    "seed": -1,
                    "stream": True,
                    "mirostat": 0,
                },
            )
            script = (
                "import sys\n"
                "from mlx_client.main import main\n"
                "raise SystemExit(main(sys.argv[1:]))\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    "--config_file",
                    old_cfg,
                    "--param_file",
                    old_params,
                    "--prompt",
                    "hello",
                    "--no_save_history",
                ],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=30,
            )
            req = server.requests[0]
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("legacy ok", proc.stdout)
        self.assertIn("旧版配置", proc.stderr)
        self.assertIn("已忽略", proc.stderr)
        messages = req["body"]["messages"]
        # The old template / stop sequence are gone; system_sequence becomes
        # the single system message and the server uses its own template.
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Old system prompt"},
                {"role": "user", "content": "hello"},
            ],
        )
        self.assertEqual(req["body"]["max_tokens"], 128)
        self.assertEqual(req["body"]["temperature"], 0.6)
        self.assertNotIn("seed", req["body"])
        self.assertEqual(req["body"]["stream_options"], {"include_usage": True})
        self.assertNotIn("chat_template_kwargs", req["body"])

    def test_image_only_and_error_codes(self):
        spec = {
            "kind": "sse",
            "content": ["image only answer"],
            "usage": None,
        }
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            cfg = write_json(os.path.join(tmp, "config.json"), {"base_url": server.base_url})
            img = make_png(os.path.join(tmp, "only.png"))
            code, out, err = run_main(
                [
                    "--config_file",
                    cfg,
                    "--prompt",
                    "",
                    "--image",
                    img,
                    "--no_save_history",
                ]
            )
            req = server.requests[0]
            self.assertEqual(code, 0, msg=err)
            self.assertIn("image only answer", out)
            parts = req["body"]["messages"][0]["content"]
            self.assertEqual([p["type"] for p in parts], ["image_url"])

            # No prompt and no image -> exit code 2
            code2, _, err2 = run_main(
                ["--config_file", cfg, "--prompt", "", "--no_save_history"]
            )
            self.assertEqual(code2, 2)
            self.assertIn("--prompt", err2)

            # Missing config -> exit code 2
            code3, _, err3 = run_main(
                ["--config_file", os.path.join(tmp, "nope.json"), "--prompt", "x"]
            )
            self.assertEqual(code3, 2)
            self.assertIn("配置文件不存在", err3)

            # Missing image -> exit code 1
            code4, _, err4 = run_main(
                [
                    "--config_file",
                    cfg,
                    "--prompt",
                    "x",
                    "--image",
                    os.path.join(tmp, "nope.png"),
                    "--no_save_history",
                ]
            )
            self.assertEqual(code4, 1)
            self.assertIn("附加图片失败", err4)

    def test_server_error_returns_1(self):
        spec = {
            "kind": "http_error",
            "status": 500,
            "json": {"error": {"message": "boom"}},
        }
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"), {"base_url": server.base_url}
            )
            code, out, err = run_main(
                ["--config_file", cfg, "--prompt", "hi", "--no_save_history"]
            )
        self.assertEqual(code, 1)
        self.assertIn("Error:", err)
        self.assertIn("boom", err)


class HistoryContinuityTests(unittest.TestCase):
    def test_two_turns_with_history_file_keep_exact_prefix(self):
        responses = [
            {
                "kind": "sse",
                "reasoning": ["think1"],
                "content": ["answer1"],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 3,
                    "total_tokens": 103,
                    "prompt_tokens_details": {"cached_tokens": 60},
                },
            },
            {
                "kind": "sse",
                "reasoning": ["think2"],
                "content": ["answer2"],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 3,
                    "total_tokens": 303,
                    "prompt_tokens_details": {"cached_tokens": 290},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp, FakeServer(responses) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"),
                {
                    "base_url": server.base_url,
                    "system_prompt": "System stays fixed.",
                    "reasoning_effort": "low",
                },
            )
            hist = os.path.join(tmp, "chat.json")
            img = make_png(os.path.join(tmp, "pic.png"))
            code1, out1, err1 = run_main(
                [
                    "--config_file",
                    cfg,
                    "--history_file",
                    hist,
                    "--prompt",
                    "first with image",
                    "--image",
                    img,
                ]
            )
            self.assertEqual(code1, 0, msg=err1)
            self.assertIn("answer1", out1)
            self.assertTrue(os.path.isfile(hist))
            with open(hist, "r", encoding="utf-8") as fh:
                saved1 = json.load(fh)
            self.assertEqual(saved1["format"], "mlx-lm-client-history")
            self.assertEqual(saved1["version"], 2)
            self.assertEqual(
                saved1["settings"],
                {
                    "system_prompt": "System stays fixed.",
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "reasoning_effort": "low",
                    },
                },
            )
            self.assertEqual([m["role"] for m in saved1["messages"]], ["system", "user", "assistant"])
            self.assertEqual(saved1["messages"][2]["reasoning"], "think1")

            code2, out2, err2 = run_main(
                [
                    "--config_file",
                    cfg,
                    "--history_file",
                    hist,
                    "--prompt",
                    "second turn",
                ]
            )
            self.assertEqual(code2, 0, msg=err2)
            self.assertIn("answer2", out2)
            req1, req2 = [r["body"] for r in server.requests]
            with open(hist, "r", encoding="utf-8") as fh:
                saved2 = json.load(fh)
        self.assertEqual(
            dump(req1["messages"]), dump(req2["messages"][: len(req1["messages"])])
        )
        self.assertEqual(
            req1["messages"], saved1["messages"][: len(req1["messages"])]
        )
        self.assertEqual(len(saved1["messages"]), len(req1["messages"]) + 1)
        self.assertEqual(
            req1["chat_template_kwargs"], req2["chat_template_kwargs"]
        )
        self.assertEqual(
            req1["messages"][1]["content"][0]["image_url"]["url"],
            req2["messages"][1]["content"][0]["image_url"]["url"],
        )
        self.assertEqual(
            req2["messages"][-1], {"role": "user", "content": "second turn"}
        )
        self.assertEqual(
            [m["role"] for m in saved2["messages"]],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(saved2["messages"][4]["reasoning"], "think2")

    def test_no_save_history_does_not_modify_file(self):
        responses = [
            {"kind": "sse", "content": ["a1"], "usage": None},
            {"kind": "sse", "content": ["a2"], "usage": None},
        ]
        with tempfile.TemporaryDirectory() as tmp, FakeServer(responses) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"), {"base_url": server.base_url}
            )
            hist = os.path.join(tmp, "chat.json")
            code1, _, _ = run_main(
                ["--config_file", cfg, "--history_file", hist, "--prompt", "one"]
            )
            self.assertEqual(code1, 0)
            with open(hist, "r", encoding="utf-8") as fh:
                before = fh.read()
            code2, out2, _ = run_main(
                [
                    "--config_file",
                    cfg,
                    "--history_file",
                    hist,
                    "--prompt",
                    "two",
                    "--no_save_history",
                ]
            )
            with open(hist, "r", encoding="utf-8") as fh:
                after = fh.read()
            req2 = server.requests[1]["body"]
        self.assertEqual(code2, 0)
        self.assertIn("a2", out2)
        self.assertEqual(before, after)
        self.assertEqual(
            [m["role"] for m in req2["messages"]],
            ["user", "assistant", "user"],
        )


class InteractiveCliTests(unittest.TestCase):
    def test_repl_image_once_and_quit(self):
        responses = [
            {
                "kind": "sse",
                "reasoning": ["repl thinking"],
                "content": ["repl answer 1"],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 3,
                    "total_tokens": 83,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            },
            {
                "kind": "sse",
                "content": ["repl answer 2"],
                "usage": {
                    "prompt_tokens": 150,
                    "completion_tokens": 3,
                    "total_tokens": 153,
                    "prompt_tokens_details": {"cached_tokens": 148},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp, FakeServer(responses) as server:
            cfg = write_json(
                os.path.join(tmp, "config.json"),
                {
                    "base_url": server.base_url,
                    "system_prompt": "sys ",
                    "user_name": "Me",
                    "assistant_name": "Bot",
                },
            )
            img = make_png(os.path.join(tmp, "shot.png"))
            shot_url = Attachment.from_path(img).data_url
            hist = os.path.join(tmp, "repl-history.json")
            stdin = (
                f"/image {img}\n"
                "first question\n"
                "/help\n"
                "second question\n"
                "/quit\n"
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    ENTRY,
                    "--config_file",
                    cfg,
                    "--history_file",
                    hist,
                    "--cli",
                ],
                input=stdin,
                cwd=tmp,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("repl answer 1", proc.stdout)
            self.assertIn("repl answer 2", proc.stdout)
            self.assertIn("/image PATH", proc.stdout)  # /help output
            self.assertIn("Me: first question", proc.stdout)
            self.assertIn("Bot: ", proc.stdout)
            self.assertIn("cached 20/80 (25.0%)", proc.stdout)
            self.assertIn("cached 148/150", proc.stdout)
            self.assertEqual(len(server.requests), 2)
            req1, req2 = [r["body"] for r in server.requests]
            with open(hist, "r", encoding="utf-8") as fh:
                saved = json.load(fh)

        self.assertEqual(
            req1["messages"],
            [
                {"role": "system", "content": "sys "},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": shot_url},
                        },
                        {"type": "text", "text": "first question"},
                    ],
                },
            ],
        )
        # Second turn: images are NOT resent, prefix identical to turn 1.
        self.assertEqual(
            dump(req1["messages"]), dump(req2["messages"][: len(req1["messages"])])
        )
        self.assertEqual(
            req2["messages"][-1], {"role": "user", "content": "second question"}
        )
        self.assertEqual(
            [m["role"] for m in saved["messages"]],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(saved["messages"][2]["reasoning"], "repl thinking")
        self.assertEqual(saved["messages"][3]["content"], "second question")


if __name__ == "__main__":
    unittest.main()

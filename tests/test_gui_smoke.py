import json
import os
import tempfile
import time
import unittest
from unittest import mock

from PIL import Image

from mlx_client import gui as gui_module
from mlx_client import widgets
from mlx_client.chat import build_assistant_message, perform_generation
from mlx_client.client import ChatClient
from mlx_client.config import AppConfig
from mlx_client.conversation import Conversation, ConversationSettings, make_user_message


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class GuiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import tkinter as tk

            cls.tk = tk
            cls.root = tk.Tk()
            cls.root.withdraw()
        except Exception as exc:  # pragma: no cover - headless environments
            raise unittest.SkipTest(f"Tk unavailable: {exc}")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.root.destroy()
        except Exception:
            pass

    def setUp(self):
        self.app = None

    def tearDown(self):
        app = self.app
        if app is not None:
            app._closing = True
            app._cancel_poll()
        try:
            self.root.config(menu="")
        except Exception:
            pass
        for child in list(self.root.winfo_children()):
            try:
                child.destroy()
            except Exception:
                pass
        self.app = None
        try:
            self.root.update_idletasks()
        except Exception:
            pass

    def _make_app(self, server, tmp, **overrides):
        cfg = AppConfig(
            base_url=server.base_url,
            model="qwen4-gui",
            system_prompt="gui system",
            user_name="U",
            assistant_name="A",
            reasoning_effort="high",
            **overrides,
        )
        settings = ConversationSettings.from_raw(
            cfg.system_prompt, cfg.reasoning_effort, cfg.chat_template_kwargs
        )
        conv = Conversation.new(settings)
        self.app = gui_module.ChatApp(
            self.root,
            cfg,
            {"max_tokens": 32, "temperature": 0.1},
            conv,
            history_path=os.path.join(tmp, "gui-history.json"),
            autosave=True,
        )
        return self.app

    def _pump(self, app, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if not app.busy:
                # let queued after() callbacks flush
                self.root.update()
                return
            time.sleep(0.005)
        self.fail("GUI generation did not finish in time")

    def test_gui_send_with_attachment_and_followup_keeps_prefix(self):
        from tests.fake_server import FakeServer

        with tempfile.TemporaryDirectory() as tmp, FakeServer(
            [
                {
                    "kind": "sse",
                    "reasoning": ["gthink"],
                    "content": ["ganswer"],
                    "usage": {
                        "prompt_tokens": 80,
                        "completion_tokens": 5,
                        "total_tokens": 85,
                        "prompt_tokens_details": {"cached_tokens": 40},
                    },
                },
                {
                    "kind": "sse",
                    "reasoning_field": "reasoning_content",
                    "reasoning": ["gthink2"],
                    "content": ["ganswer2"],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 5,
                        "total_tokens": 205,
                        "prompt_tokens_details": {"cached_tokens": 160},
                    },
                },
            ]
        ) as server:
            app = self._make_app(server, tmp)
            # Attach image through the real attachment list + strip
            from mlx_client.images import Attachment

            buf_path = os.path.join(tmp, "pic.png")
            Image.new("RGB", (6, 4), (50, 60, 70)).save(buf_path, format="PNG")
            att = Attachment.from_path(buf_path)
            app._add_attachments([att])
            self.assertEqual(len(app.attachment_strip.winfo_children()), 1)
            self.assertEqual(len(app.pending_attachments), 1)

            app.user_text_area.insert("1.0", "hello gui")
            app._on_send()
            self.assertTrue(app.busy)
            self.assertEqual(app.user_text_area.get("1.0", "end-1c").strip(), "")
            self.assertEqual(app.pending_attachments, [])
            self.assertEqual(len(app.attachment_strip.winfo_children()), 0)
            self._pump(app)

            self.assertFalse(app.busy)
            transcript = app.text_window.get("1.0", "end-1c")
            self.assertIn("U: ", transcript)
            self.assertIn("A: ", transcript)
            self.assertIn("hello gui", transcript)
            self.assertIn("gthink", transcript)
            self.assertIn("ganswer", transcript)
            self.assertIn("cached 40/80 (50.0%)", app.status_var.get())
            # Image thumbnail was inserted into the transcript
            self.assertGreaterEqual(len(app._photo_refs), 1)

            hist_path = os.path.join(tmp, "gui-history.json")
            with open(hist_path, "r", encoding="utf-8") as fh:
                saved1 = json.load(fh)
            self.assertEqual(
                [m["role"] for m in saved1["messages"]],
                ["system", "user", "assistant"],
            )
            self.assertEqual(saved1["messages"][2]["reasoning"], "gthink")
            self.assertEqual(saved1["settings"]["reasoning_effort"], "high")

            # Second turn without image
            app.user_text_area.insert("1.0", "second gui")
            app._on_send()
            self._pump(app)
            self.assertFalse(app.busy)
            transcript2 = app.text_window.get("1.0", "end-1c")
            self.assertIn("ganswer2", transcript2)
            self.assertIn("cached 160/200 (80.0%)", app.status_var.get())
            self.assertEqual(len(app.pending_attachments), 0)

            req1, req2 = [r["body"] for r in server.requests]
            with open(hist_path, "r", encoding="utf-8") as fh:
                saved2 = json.load(fh)

        self.assertEqual(req1["messages"], saved1["messages"][: len(req1["messages"])])
        self.assertEqual(
            dump(req1["messages"]), dump(req2["messages"][: len(req1["messages"])])
        )
        self.assertEqual(
            req2["messages"][-1], {"role": "user", "content": "second gui"}
        )
        self.assertEqual(req1["chat_template_kwargs"], req2["chat_template_kwargs"])
        self.assertEqual(
            req1["messages"][1]["content"][0]["image_url"]["url"], att.data_url
        )
        self.assertEqual(
            req2["messages"][1]["content"][0]["image_url"]["url"], att.data_url
        )
        self.assertEqual(req1["stream_options"], {"include_usage": True})
        self.assertEqual(
            [m["role"] for m in saved2["messages"]],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertIn("reasoning_content", saved2["messages"][4])
        self.assertEqual(saved2["messages"][4]["reasoning_content"], "gthink2")

    def test_gui_error_restores_draft_and_removes_partial_turn(self):
        from tests.fake_server import FakeServer
        from mlx_client.images import Attachment

        spec = {
            "kind": "http_error",
            "status": 400,
            "json": {"error": {"message": "bad image size"}},
        }
        with tempfile.TemporaryDirectory() as tmp, FakeServer([spec]) as server:
            app = self._make_app(server, tmp)
            # create a real attachment
            buf_path = os.path.join(tmp, "pic.png")
            Image.new("RGB", (3, 3), (1, 2, 3)).save(buf_path, format="PNG")
            att = Attachment.from_path(buf_path)
            app._add_attachments([att])
            app.user_text_area.insert("1.0", "will fail")
            app._on_send()
            self._pump(app)
            self.assertFalse(app.busy)
            transcript = app.text_window.get("1.0", "end-1c")
            self.assertIn("Error:", transcript)
            self.assertIn("bad image size", transcript)
            self.assertNotIn("will fail", transcript)
            self.assertEqual(
                app.user_text_area.get("1.0", "end-1c").strip(), "will fail"
            )
            self.assertEqual(len(app.pending_attachments), 1)
            self.assertEqual(app.pending_attachments[0].data_url, att.data_url)
            self.assertEqual(len(app.attachment_strip.winfo_children()), 1)
            self.assertFalse(app.conversation.has_user_messages)
            self.assertFalse(os.path.exists(os.path.join(tmp, "gui-history.json")))

    def test_effort_change_forces_new_conversation_with_new_settings(self):
        from tests.fake_server import FakeServer

        with tempfile.TemporaryDirectory() as tmp, FakeServer() as server:
            app = self._make_app(server, tmp)
            app.conversation.append(make_user_message("existing question"))
            app._render_conversation()
            old_settings = app.conversation.settings
            self.assertEqual(old_settings.reasoning_effort, "high")

            # Cancel: keep old settings and old conversation
            app.effort_combo.set("low")
            with mock.patch.object(gui_module.messagebox, "askyesno", return_value=False):
                app._on_effort_selected()
            self.assertEqual(app.conversation.settings, old_settings)
            self.assertEqual(app.effort_combo.get(), "high")

            # Confirm: start a new conversation with the new preset
            app.effort_combo.set("off")
            with mock.patch.object(gui_module.messagebox, "askyesno", return_value=True) as ask:
                app._on_effort_selected()
                self.assertTrue(ask.called)
            self.assertEqual(app.conversation.settings.reasoning_effort, "off")
            self.assertEqual(
                app.conversation.settings.chat_template_kwargs,
                {"enable_thinking": False},
            )
            self.assertFalse(app.conversation.has_user_messages)
            self.assertEqual(
                app.conversation.snapshot(),
                [{"role": "system", "content": "gui system"}],
            )
            self.assertIsNone(app.save_path)
            self.assertEqual(app.effort_combo.get(), "off")
            self.assertEqual(app.effort_var.get(), "off")

    def test_search_next_wraps_without_recursion(self):
        from tests.fake_server import FakeServer

        with tempfile.TemporaryDirectory() as tmp, FakeServer() as server:
            app = self._make_app(server, tmp)
            widget = app.text_window
            widget.search_query = "gui system"
            widget.search_pos = "1.0"
            widget.search_active = False
            widget.search_wrapped = False
            widgets.search_next(widget)
            self.assertTrue(widget.tag_ranges("current_match"))
            with mock.patch.object(widgets.messagebox, "showinfo") as info:
                # next search from after the match wraps once then finds it again
                widgets.search_next(widget)
                self.assertTrue(widget.tag_ranges("current_match"))
                # search for a term that does not exist -> wraps, then reports
                widget.search_query = "definitely-not-present"
                widget.search_pos = "1.0"
                widget.search_wrapped = False
                widgets.search_next(widget)
                self.assertTrue(info.called)
                self.assertFalse(widget.search_active)


if __name__ == "__main__":
    unittest.main()

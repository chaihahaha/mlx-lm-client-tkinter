import base64
import io
import json
import os
import tempfile
import unittest

from PIL import Image

from mlx_client.conversation import (
    Conversation,
    ConversationSettings,
    HistoryError,
    assistant_reasoning_text,
    content_blocks,
    load_history_file,
    make_user_message,
    save_history_file,
)
from mlx_client.images import Attachment


def make_png(color=(255, 0, 0), size=(4, 3)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class ImageTests(unittest.TestCase):
    def test_from_bytes_and_content_part_is_fresh_and_exact(self):
        data = make_png()
        att = Attachment.from_bytes(data, filename="a.png")
        self.assertEqual(att.mime, "image/png")
        self.assertEqual((att.width, att.height), (4, 3))
        self.assertEqual(att.byte_size, len(data))
        part1 = att.to_content_part()
        part2 = att.to_content_part()
        self.assertIsNot(part1, part2)
        self.assertEqual(
            part1, {"type": "image_url", "image_url": {"url": att.data_url}}
        )
        self.assertEqual(part1["image_url"]["url"], part2["image_url"]["url"])
        # data URL is base64 of the original bytes, untouched
        payload = att.data_url.split(",", 1)[1]
        self.assertEqual(base64.b64decode(payload), data)
        # mutating returned dict does not affect attachment
        part1["image_url"]["url"] = "changed"
        self.assertEqual(part2["image_url"]["url"], att.data_url)

    def test_from_path_preserves_original_bytes(self):
        data = make_png((1, 2, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "img.png")
            with open(path, "wb") as fh:
                fh.write(data)
            att = Attachment.from_path(path)
        self.assertEqual(att.filename, "img.png")
        self.assertEqual(base64.b64decode(att.data_url.split(",", 1)[1]), data)

    def test_from_pil_and_roundtrip_data_url(self):
        img = Image.new("RGB", (5, 4), (10, 20, 30))
        att = Attachment.from_pil(img, filename="clip.png")
        self.assertEqual(att.mime, "image/png")
        self.assertEqual((att.width, att.height), (5, 4))
        again = Attachment.from_data_url(att.data_url)
        self.assertEqual(again.data_url, att.data_url)
        self.assertEqual((again.width, again.height), (5, 4))

    def test_invalid_images(self):
        with self.assertRaises(ValueError):
            Attachment.from_bytes(b"", filename="a.png")
        with self.assertRaises(ValueError):
            Attachment.from_bytes(b"hello world", filename="a.txt")
        with self.assertRaises(Exception):
            Attachment.from_data_url("http://example.com/a.png")


class UserMessageTests(unittest.TestCase):
    def test_text_only_is_plain_string(self):
        self.assertEqual(make_user_message("hello"), {"role": "user", "content": "hello"})
        self.assertEqual(make_user_message("", []), {"role": "user", "content": ""})

    def test_images_come_before_text_in_order(self):
        a1 = Attachment.from_bytes(make_png((1, 0, 0)), filename="1.png")
        a2 = Attachment.from_bytes(make_png((0, 1, 0)), filename="2.png")
        msg = make_user_message("describe", [a1, a2])
        self.assertEqual(msg["role"], "user")
        parts = msg["content"]
        self.assertEqual([p["type"] for p in parts], ["image_url", "image_url", "text"])
        self.assertEqual(parts[0]["image_url"]["url"], a1.data_url)
        self.assertEqual(parts[1]["image_url"]["url"], a2.data_url)
        self.assertEqual(parts[2], {"type": "text", "text": "describe"})

    def test_image_only_has_no_text_part(self):
        a1 = Attachment.from_bytes(make_png(), filename="1.png")
        msg = make_user_message("   ", [a1])
        self.assertEqual([p["type"] for p in msg["content"]], ["image_url"])

    def test_content_blocks_parsing(self):
        a1 = Attachment.from_bytes(make_png(), filename="1.png")
        content = make_user_message("hi", [a1])["content"]
        blocks = content_blocks(content)
        self.assertEqual(blocks[0], ("image_url", a1.data_url))
        self.assertEqual(blocks[1], ("text", "hi"))
        self.assertEqual(content_blocks("plain"), [("text", "plain")])
        self.assertEqual(content_blocks(None), [])


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.settings = ConversationSettings.from_raw("sys prompt", "high", {"extra": 1})
        self.att = Attachment.from_bytes(make_png(), filename="pic.png")

    def test_settings_freeze_and_effective_kwargs(self):
        self.assertEqual(self.settings.reasoning_effort, "high")
        self.assertEqual(
            self.settings.chat_template_kwargs,
            {"enable_thinking": True, "reasoning_effort": "high", "extra": 1},
        )
        kwargs = self.settings.chat_template_kwargs
        kwargs["enable_thinking"] = False
        self.assertTrue(self.settings.chat_template_kwargs["enable_thinking"])
        off = ConversationSettings.from_raw("s", "off", {"reasoning_effort": "high"})
        self.assertEqual(off.chat_template_kwargs, {"enable_thinking": False})
        default = ConversationSettings.from_raw("s", "default", {"a": 1})
        self.assertEqual(default.chat_template_kwargs, {"a": 1})

    def test_new_prepends_system_prompt_once(self):
        conv = Conversation.new(self.settings)
        self.assertEqual(conv.snapshot(), [{"role": "system", "content": "sys prompt"}])
        empty = Conversation.new(ConversationSettings())
        self.assertEqual(empty.snapshot(), [])
        self.assertFalse(empty.has_user_messages)

    def test_snapshot_isolation_and_no_in_place_mutation(self):
        conv = Conversation.new(self.settings)
        user_msg = make_user_message("hello", [self.att])
        conv.append(user_msg)
        # mutating the caller's message after append must not change history
        user_msg["content"][-1]["text"] = "MUTATED"
        user_msg["content"][0]["image_url"]["url"] = "changed"
        snap = conv.snapshot()
        self.assertEqual(snap[-1]["content"][-1]["text"], "hello")
        self.assertEqual(snap[-1]["content"][0]["image_url"]["url"], self.att.data_url)
        # mutating a snapshot must not change history
        snap[-1]["content"].append({"type": "text", "text": "extra"})
        self.assertEqual(len(conv.snapshot()[-1]["content"]), 2)
        fp_before = conv.prefix_fingerprint

        # snapshot_with must deep copy pending messages and stored ones
        pending = make_user_message("next")
        req = conv.snapshot_with(pending)
        pending["content"] = "changed later"
        req[0]["content"] = "mutated snapshot"
        self.assertEqual(conv.prefix_fingerprint, fp_before)
        self.assertEqual(conv.snapshot()[0]["content"], "sys prompt")

    def test_append_only_preserves_prefix_exactly(self):
        conv = Conversation.new(self.settings)
        conv.append(make_user_message("q1", [self.att]))
        conv.append(
            {
                "role": "assistant",
                "content": "a1",
                "reasoning": "  raw reasoning\n",
            }
        )
        prefix = conv.snapshot()
        fp = conv.prefix_fingerprint
        conv.append(make_user_message("q2"))
        now = conv.snapshot()
        self.assertEqual(now[: len(prefix)], prefix)
        self.assertEqual(now[-1], {"role": "user", "content": "q2"})
        self.assertNotEqual(conv.prefix_fingerprint, fp)
        # The image data URL string is byte-identical across snapshots
        self.assertEqual(
            now[1]["content"][0]["image_url"]["url"],
            prefix[1]["content"][0]["image_url"]["url"],
        )

    def test_drop_trailing_assistant_only(self):
        conv = Conversation.new(ConversationSettings())
        conv.append(make_user_message("q1"))
        conv.append({"role": "assistant", "content": "a1"})
        conv.append({"role": "user", "content": "q2"})
        conv.append({"role": "assistant", "content": "a2"})
        conv.append({"role": "assistant", "content": "a2b"})
        self.assertTrue(conv.drop_trailing_assistant())
        self.assertEqual(
            conv.snapshot(),
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
        )
        self.assertFalse(conv.drop_trailing_assistant())

    def test_validation(self):
        with self.assertRaises(HistoryError):
            Conversation(ConversationSettings(), [{"content": "x"}])
        with self.assertRaises(HistoryError):
            Conversation(ConversationSettings(), [{"role": "user"}])
        conv = Conversation.new(ConversationSettings())
        with self.assertRaises(HistoryError):
            conv.append({"role": "user"})  # type: ignore[arg-type]

    def test_assistant_reasoning_and_content_blocks(self):
        self.assertEqual(
            assistant_reasoning_text({"reasoning": "r"}), "r"
        )
        self.assertEqual(
            assistant_reasoning_text({"reasoning": "r", "reasoning_content": "rc"}), "rc"
        )
        self.assertEqual(
            assistant_reasoning_text({"reasoning_content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
            "ab",
        )
        self.assertEqual(assistant_reasoning_text({"content": "x"}), "")


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.settings = ConversationSettings.from_raw("sys", "low", {"k": True})
        self.att = Attachment.from_bytes(make_png((9, 8, 7)), filename="x.png")

    def test_v2_roundtrip_preserves_everything(self):
        conv = Conversation.new(self.settings)
        conv.append(make_user_message("look", [self.att]))
        conv.append(
            {
                "role": "assistant",
                "content": "answer  ",
                "reasoning_content": "think\n",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "history.json")
            save_history_file(path, conv)
            loaded, notes = load_history_file(path, ConversationSettings())
        self.assertEqual(notes, [])
        self.assertEqual(loaded.snapshot(), conv.snapshot())
        self.assertEqual(loaded.settings, conv.settings)
        self.assertEqual(loaded.settings.chat_template_kwargs, {"enable_thinking": True, "reasoning_effort": "low", "k": True})
        # Exact data URL string survives save/load byte-for-byte
        self.assertEqual(
            loaded.snapshot()[1]["content"][0]["image_url"]["url"], self.att.data_url
        )
        self.assertEqual(loaded.snapshot()[2]["reasoning_content"], "think\n")

    def test_legacy_history_migration_with_system_message(self):
        legacy = {
            "messages": [
                {"role": "system", "content": "legacy sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "assistant", "content": None},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.txt")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(legacy, fh)
            loaded, notes = load_history_file(path, self.settings)
        self.assertEqual(len(notes), 1)
        self.assertIn("旧版 history", notes[0])
        msgs = loaded.snapshot()
        self.assertEqual(msgs[0], {"role": "system", "content": "legacy sys"})
        self.assertEqual(loaded.settings.system_prompt, "legacy sys")
        self.assertEqual(loaded.settings.reasoning_effort, "low")
        self.assertEqual(msgs[3]["content"], "")
        self.assertEqual(len(msgs), 4)

    def test_legacy_history_without_system_prepends_default(self):
        legacy = {"messages": [{"role": "user", "content": "hi"}]}
        conv = Conversation.from_history_data(legacy, self.settings)
        self.assertEqual(
            conv.snapshot(),
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ],
        )

    def test_history_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{oops")
            with self.assertRaises(HistoryError):
                load_history_file(path, self.settings)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"format": "mlx-lm-client-history", "version": 99, "messages": []}, fh)
            with self.assertRaises(HistoryError):
                load_history_file(path, self.settings)
        with self.assertRaises(HistoryError):
            load_history_file("/nonexistent/history.json", self.settings)

    def test_settings_history_dict_roundtrip(self):
        data = self.settings.to_history_dict()
        again = ConversationSettings.from_history_dict(data)
        self.assertEqual(again, self.settings)
        # idempotent even for the off preset
        off = ConversationSettings.from_raw("s", "off", {})
        self.assertEqual(
            ConversationSettings.from_history_dict(off.to_history_dict()), off
        )


if __name__ == "__main__":
    unittest.main()

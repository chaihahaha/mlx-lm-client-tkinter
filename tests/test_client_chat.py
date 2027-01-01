import io
import json
import os
import socket
import tempfile
import time
import unittest

from PIL import Image

from mlx_client.chat import build_assistant_message, perform_generation
from mlx_client.client import (
    Cancellation,
    ChatClient,
    ChatRequestError,
    Delta,
    Usage,
    format_usage,
)
from mlx_client.config import AppConfig
from mlx_client.conversation import (
    Conversation,
    ConversationSettings,
    load_history_file,
    make_user_message,
    save_history_file,
)
from mlx_client.images import Attachment
from tests.fake_server import FakeServer, slow_cancel_response


def make_png(color=(12, 34, 56), size=(3, 2)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


class PayloadTests(unittest.TestCase):
    def test_endpoint_normalization(self):
        client = ChatClient("http://10.0.0.2:8080/v1/completions")
        self.assertEqual(client.endpoint, "http://10.0.0.2:8080/v1/chat/completions")
        client2 = ChatClient("http://10.0.0.2:8080")
        self.assertEqual(client2.endpoint, "http://10.0.0.2:8080/v1/chat/completions")

    def test_build_payload_filters_and_deep_copies(self):
        client = ChatClient("http://127.0.0.1:1/v1")  # no model -> omitted
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "text", "text": "hi"},
                ],
            }
        ]
        kwargs = {"enable_thinking": True, "reasoning_effort": "high"}
        payload = client.build_payload(
            messages,
            params={
                "temperature": 0.7,
                "max_tokens": 64,
                "min_p": 0.0,
                "stop": None,
                "seed": -1,
                "bogus": 123,
                "logit_bias": {"1": 2},
            },
            chat_template_kwargs=kwargs,
        )
        self.assertEqual(payload["stream"], True)
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertNotIn("model", payload)
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["max_tokens"], 64)
        self.assertEqual(payload["min_p"], 0.0)
        self.assertEqual(payload["logit_bias"], {"1": 2})
        for absent in ("stop", "seed", "bogus"):
            self.assertNotIn(absent, payload)
        self.assertEqual(payload["chat_template_kwargs"], kwargs)
        self.assertEqual(payload["messages"], messages)
        # Deep copies: mutating sources does not change the built payload.
        messages[0]["content"][1]["text"] = "MUTATED"
        kwargs["enable_thinking"] = False
        payload["messages"][0]["content"][0]["image_url"]["url"] = "changed"
        self.assertEqual(payload["messages"][0]["content"][1]["text"], "hi")
        self.assertEqual(payload["chat_template_kwargs"]["enable_thinking"], True)
        # ...and mutating the payload does not change the sources.
        self.assertEqual(messages[0]["content"][1]["text"], "MUTATED")
        self.assertEqual(kwargs["enable_thinking"], False)

    def test_build_payload_model_seed_and_no_empty_kwargs(self):
        client = ChatClient("http://127.0.0.1:1/v1", model="qwen4")
        payload = client.build_payload(
            [{"role": "user", "content": "x"}],
            params={"seed": 42},
            chat_template_kwargs={},
            stream=False,
        )
        self.assertEqual(payload["model"], "qwen4")
        self.assertEqual(payload["seed"], 42)
        self.assertFalse(payload["stream"])
        self.assertNotIn("stream_options", payload)
        self.assertNotIn("chat_template_kwargs", payload)

    def test_from_config(self):
        cfg = AppConfig(
            base_url="http://h:1/v1",
            model="m",
            api_key="key",
            connect_timeout=1.5,
            read_timeout=2.5,
        )
        client = ChatClient.from_config(cfg)
        self.assertEqual(client.endpoint, "http://h:1/v1/chat/completions")
        self.assertEqual(client.model, "m")
        headers = client._headers()
        self.assertEqual(headers["Authorization"], "Bearer key")
        self.assertEqual(headers["Accept"], "text/event-stream")


class UsageFormatTests(unittest.TestCase):
    def test_usage_from_dict_and_format(self):
        usage = Usage.from_dict(
            {
                "prompt_tokens": 120,
                "completion_tokens": 7,
                "total_tokens": 127,
                "prompt_tokens_details": {"cached_tokens": 100},
            }
        )
        self.assertEqual(usage, Usage(120, 7, 127, 100))
        text = format_usage(usage, elapsed=2.0, ttft=0.5)
        self.assertIn("prompt 120", text)
        self.assertIn("cached 100/120 (83.3%)", text)
        self.assertIn("gen 7", text)
        self.assertIn("ttft 0.50s", text)
        # fallback cache field name
        usage2 = Usage.from_dict({"prompt_tokens": 10, "prompt_cache_hit_tokens": 4})
        self.assertEqual(usage2.cached_tokens, 4)
        self.assertEqual(format_usage(None), "无 usage 信息")


class StreamingTests(unittest.TestCase):
    def test_sse_stream_parsing_and_request_shape(self):
        spec = {
            "kind": "sse",
            "reasoning": ["think ", "more"],
            "content": ["Hello", " world"],
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 7,
                "total_tokens": 127,
                "prompt_tokens_details": {"cached_tokens": 100},
            },
        }
        with FakeServer([spec]) as server:
            client = ChatClient(server.base_url, model="qwen4-test")
            messages = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ]
            deltas = []
            usages = []
            result = perform_generation(
                client,
                messages,
                params={"temperature": 0.3, "max_tokens": 32},
                chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"},
                on_delta=deltas.append,
                on_usage=usages.append,
            )
            self.assertEqual(len(server.requests), 1)
            req = server.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["accept"], "text/event-stream")
        body = req["body"]
        self.assertEqual(body["model"], "qwen4-test")
        self.assertEqual(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["temperature"], 0.3)
        self.assertEqual(body["max_tokens"], 32)
        self.assertEqual(
            body["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "high"},
        )

        self.assertEqual(result.content, "Hello world")
        self.assertEqual(result.reasoning, "think more")
        self.assertEqual(result.reasoning_field, "reasoning")
        self.assertEqual(result.finish_reason, "stop")
        self.assertFalse(result.canceled)
        self.assertIsNotNone(result.usage)
        self.assertEqual(result.usage.cached_tokens, 100)
        self.assertEqual(result.usage.prompt_tokens, 120)
        self.assertEqual(result.usage.completion_tokens, 7)
        self.assertEqual(len(deltas), 4)
        self.assertEqual(len(usages), 1)
        self.assertIsNotNone(result.ttft)
        self.assertGreaterEqual(result.elapsed, 0.0)
        message = build_assistant_message(result)
        self.assertEqual(
            message,
            {"role": "assistant", "content": "Hello world", "reasoning": "think more"},
        )

    def test_reasoning_content_field_preserved(self):
        spec = {
            "kind": "sse",
            "reasoning_field": "reasoning_content",
            "reasoning": ["rc"],
            "content": ["done"],
            "usage": None,
        }
        with FakeServer([spec]) as server:
            client = ChatClient(server.base_url)
            result = perform_generation(client, [{"role": "user", "content": "x"}])
        self.assertEqual(result.reasoning_field, "reasoning_content")
        self.assertEqual(
            build_assistant_message(result),
            {"role": "assistant", "content": "done", "reasoning_content": "rc"},
        )
        self.assertEqual(result.reasoning_field, "reasoning_content")

    def test_build_assistant_message_empty(self):
        from mlx_client.chat import GenerationResult

        self.assertIsNone(build_assistant_message(GenerationResult()))
        self.assertIsNone(build_assistant_message(GenerationResult(content="", reasoning="")))

    def test_non_stream_json_response(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "full answer",
                        "reasoning": "full thought",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
        }
        with FakeServer([{"kind": "json", "payload": payload}]) as server:
            client = ChatClient(server.base_url)
            deltas = []
            result = perform_generation(
                client, [{"role": "user", "content": "x"}], on_delta=deltas.append
            )
        self.assertEqual(result.content, "full answer")
        self.assertEqual(result.reasoning, "full thought")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage.cached_tokens, 5)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(
            build_assistant_message(result),
            {"role": "assistant", "content": "full answer", "reasoning": "full thought"},
        )

    def test_http_error(self):
        spec = {
            "kind": "http_error",
            "status": 400,
            "json": {"error": {"message": "bad image input"}},
        }
        with FakeServer([spec], default=spec) as server:
            client = ChatClient(server.base_url)
            with self.assertRaises(ChatRequestError) as ctx:
                perform_generation(client, [{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("bad image input", str(ctx.exception))
        self.assertIn("400", str(ctx.exception))

    def test_json_error_with_http_200(self):
        spec = {"kind": "json", "payload": {"error": {"message": "model not loaded"}}}
        with FakeServer([spec]) as server:
            client = ChatClient(server.base_url)
            with self.assertRaises(ChatRequestError) as ctx:
                perform_generation(client, [{"role": "user", "content": "x"}])
        self.assertIn("model not loaded", str(ctx.exception))

    def test_sse_error_event(self):
        spec = {
            "kind": "sse",
            "content": ["part"],
            "error_event": {"error": {"message": "out of memory"}},
        }
        with FakeServer([spec]) as server:
            client = ChatClient(server.base_url)
            with self.assertRaises(ChatRequestError) as ctx:
                perform_generation(client, [{"role": "user", "content": "x"}])
        self.assertIn("out of memory", str(ctx.exception))

    def test_connection_error(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        client = ChatClient(f"http://127.0.0.1:{port}/v1", connect_timeout=1.0)
        with self.assertRaises(ChatRequestError):
            perform_generation(client, [{"role": "user", "content": "x"}])

    def test_cancellation_before_start_sends_nothing(self):
        with FakeServer([{"kind": "sse", "content": ["x"]}]) as server:
            client = ChatClient(server.base_url)
            cancel = Cancellation()
            cancel.cancel()
            result = perform_generation(
                client, [{"role": "user", "content": "x"}], cancellation=cancel
            )
            items = list(client.stream_chat([{"role": "user", "content": "x"}], cancellation=cancel))
            time.sleep(0.05)
            self.assertEqual(len(server.requests), 0)
        self.assertTrue(result.canceled)
        self.assertEqual(result.content, "")
        self.assertEqual(items, [])

    def test_cancel_after_first_delta_is_fast(self):
        with FakeServer([slow_cancel_response]) as server:
            client = ChatClient(server.base_url)
            cancel = Cancellation()

            def on_delta(delta):
                if delta.content:
                    cancel.cancel()

            start = time.monotonic()
            result = perform_generation(
                client,
                [{"role": "user", "content": "x"}],
                cancellation=cancel,
                on_delta=on_delta,
            )
            elapsed = time.monotonic() - start
        self.assertTrue(result.canceled)
        self.assertEqual(result.content, "partial")
        self.assertLess(elapsed, 2.0)


class CacheSafetyEndToEndTests(unittest.TestCase):
    def test_prefix_is_never_mutated_across_turns_and_history_reload(self):
        att = Attachment.from_bytes(make_png((200, 10, 10)), filename="cat.png")
        responses = [
            {
                "kind": "sse",
                "reasoning": ["look at image "],
                "content": ["It is red."],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "total_tokens": 55,
                    "prompt_tokens_details": {"cached_tokens": 10},
                },
            },
            {
                "kind": "sse",
                "reasoning_field": "reasoning_content",
                "reasoning": ["follow up thought"],
                "content": ["Second answer."],
                "usage": {
                    "prompt_tokens": 460,
                    "completion_tokens": 8,
                    "total_tokens": 468,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            },
            {
                "kind": "sse",
                "reasoning": ["third thought"],
                "content": ["Third answer."],
                "usage": {
                    "prompt_tokens": 700,
                    "completion_tokens": 6,
                    "total_tokens": 706,
                    "prompt_tokens_details": {"cached_tokens": 690},
                },
            },
        ]
        settings = ConversationSettings.from_raw(
            "You are precise.", "high", {"extra": True}
        )
        expected_kwargs = {
            "enable_thinking": True,
            "reasoning_effort": "high",
            "extra": True,
        }
        with FakeServer(responses) as server:
            client = ChatClient(server.base_url, model="Qwen4-test")
            params = {"max_tokens": 128, "temperature": 0.2}

            conv = Conversation.new(settings)
            # Turn 1: image + text
            user1 = make_user_message("What color?", [att])
            snap1 = conv.snapshot_with(user1)
            res1 = perform_generation(
                client, snap1, params, conv.settings.chat_template_kwargs
            )
            self.assertEqual(res1.content, "It is red.")
            self.assertEqual(res1.usage.cached_tokens, 10)
            conv.append(user1)
            assistant1 = build_assistant_message(res1)
            self.assertEqual(
                assistant1,
                {"role": "assistant", "content": "It is red.", "reasoning": "look at image "},
            )
            conv.append(assistant1)

            # Simulate the client being restarted from the saved history file.
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "history.json")
                save_history_file(path, conv)
                conv, notes = load_history_file(
                    path, default_settings=ConversationSettings()
                )
                self.assertEqual(notes, [])
            self.assertEqual(conv.settings, settings)
            self.assertEqual(conv.settings.chat_template_kwargs, expected_kwargs)

            # Turn 2 (different sampling params must not affect the prefix)
            user2 = make_user_message("Tell me more")
            snap2 = conv.snapshot_with(user2)
            res2 = perform_generation(
                client,
                snap2,
                {"max_tokens": 256, "temperature": 0.9},
                conv.settings.chat_template_kwargs,
            )
            self.assertEqual(res2.reasoning_field, "reasoning_content")
            conv.append(user2)
            assistant2 = build_assistant_message(res2)
            self.assertEqual(
                assistant2,
                {
                    "role": "assistant",
                    "content": "Second answer.",
                    "reasoning_content": "follow up thought",
                },
            )
            conv.append(assistant2)

            # Turn 3: append after reloading again
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "history2.json")
                save_history_file(path, conv)
                conv, _ = load_history_file(path, default_settings=settings)
            user3 = make_user_message("And now?", [att])
            snap3 = conv.snapshot_with(user3)
            res3 = perform_generation(
                client, snap3, params, conv.settings.chat_template_kwargs
            )
            self.assertEqual(res3.content, "Third answer.")

            req1, req2, req3 = [r["body"] for r in server.requests]

        # The HTTP layer received exactly the snapshots we built.
        self.assertEqual(req1["messages"], snap1)
        self.assertEqual(req2["messages"], snap2)
        self.assertEqual(req3["messages"], snap3)

        # Hard invariant: each request's message prefix is byte-for-byte
        # identical (in serialized JSON form) to the previous request's full
        # message list, including the image data URL and reasoning fields.
        def dump(obj):
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

        self.assertEqual(
            dump(req1["messages"]), dump(req2["messages"][: len(req1["messages"])])
        )
        self.assertEqual(
            dump(req2["messages"]), dump(req3["messages"][: len(req2["messages"])])
        )
        # Exact data URL string unchanged across all requests and reloads.
        url1 = req1["messages"][1]["content"][0]["image_url"]["url"]
        self.assertEqual(url1, att.data_url)
        self.assertEqual(
            req2["messages"][1]["content"][0]["image_url"]["url"], url1
        )
        self.assertEqual(
            req3["messages"][1]["content"][0]["image_url"]["url"], url1
        )
        self.assertEqual(
            req3["messages"][-1]["content"][0]["image_url"]["url"], url1
        )
        # Exactly one system message at the very front in every request.
        for req in (req1, req2, req3):
            self.assertEqual(
                req["messages"][0], {"role": "system", "content": "You are precise."}
            )
            self.assertEqual(
                sum(1 for m in req["messages"] if m["role"] == "system"), 1
            )
            self.assertEqual(req["chat_template_kwargs"], expected_kwargs)
        self.assertEqual(req1["chat_template_kwargs"], req2["chat_template_kwargs"])
        self.assertEqual(req2["chat_template_kwargs"], req3["chat_template_kwargs"])
        # Assistant replies keep their exact reasoning field names.
        self.assertIn("reasoning", req2["messages"][2])
        self.assertNotIn("reasoning_content", req2["messages"][2])
        self.assertIn("reasoning_content", req3["messages"][4])
        self.assertNotIn("reasoning", req3["messages"][4])


if __name__ == "__main__":
    unittest.main()

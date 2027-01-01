"""A scripted local OpenAI-compatible /v1/chat/completions fake server for tests."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional


def default_usage(prompt: int = 120, completion: int = 7, cached: int = 100) -> Dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


class FakeServer:
    """Threaded local HTTP server that records requests and replies by script.

    ``responses`` is a list of response specs consumed in order (the last one
    repeats when more requests arrive).  A spec is either a dict or a callable
    ``fn(handler, server)``.

    Dict specs:
      * ``{"kind": "sse", "reasoning": [...], "content": [...],
          "reasoning_field": "reasoning"|"reasoning_content",
          "finish_reason": "stop"|None, "usage": dict|None|"default",
          "keepalive": bool, "done": bool, "error_event": dict|str}``
      * ``{"kind": "json", "payload": {...}}``
      * ``{"kind": "http_error", "status": 400, "json": {...}}``
    """

    def __init__(
        self,
        responses: Optional[List[Any]] = None,
        default: Optional[Any] = None,
    ) -> None:
        self.responses: List[Any] = list(responses or [])
        self.default = default
        self.requests: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        outer = self
        self._first_delta_sent = threading.Event()
        self._release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # silence test output
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    body = None
                with outer.lock:
                    outer.requests.append(
                        {
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": body,
                        }
                    )
                    index = len(outer.requests) - 1
                    if index < len(outer.responses):
                        action = outer.responses[index]
                    elif outer.default is not None:
                        action = outer.default
                    else:
                        action = {"kind": "sse", "reasoning": ["r"], "content": ["ok"]}
                try:
                    if callable(action):
                        action(self, outer)
                    else:
                        outer._send_spec(self, action)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=lambda: self.httpd.serve_forever(poll_interval=0.01), daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "FakeServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)

    def __enter__(self) -> "FakeServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # -- low level helpers usable from callable responses ------------------
    def begin_sse(self, handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True

    def write_raw(self, handler: BaseHTTPRequestHandler, text: str) -> None:
        handler.wfile.write(text.encode("utf-8"))
        handler.wfile.flush()

    def write_data(self, handler: BaseHTTPRequestHandler, obj: Any) -> None:
        if isinstance(obj, str):
            payload = obj
        else:
            payload = json.dumps(obj, ensure_ascii=False)
        self.write_raw(handler, f"data: {payload}\n\n")

    def write_comment(self, handler: BaseHTTPRequestHandler, text: str) -> None:
        self.write_raw(handler, f": {text}\n\n")

    # -- scripted responses ------------------------------------------------
    def _send_spec(self, handler: BaseHTTPRequestHandler, spec: Dict[str, Any]) -> None:
        kind = spec.get("kind", "sse")
        if kind == "http_error":
            body = json.dumps(
                spec.get("json", {"error": {"message": "server error"}}),
                ensure_ascii=False,
            ).encode("utf-8")
            handler.send_response(int(spec.get("status", 400)))
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.close_connection = True
            handler.wfile.write(body)
            handler.wfile.flush()
            return
        if kind == "json":
            body = json.dumps(spec.get("payload", {}), ensure_ascii=False).encode("utf-8")
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.close_connection = True
            handler.wfile.write(body)
            handler.wfile.flush()
            return
        if kind != "sse":
            raise ValueError(f"unknown spec kind: {kind}")

        self.begin_sse(handler)
        if spec.get("keepalive", True):
            self.write_comment(handler, "keepalive 0/1")
        if spec.get("head_delay"):
            time.sleep(float(spec["head_delay"]))
        field = spec.get("reasoning_field", "reasoning")
        for piece in spec.get("reasoning", []):
            self.write_data(
                handler,
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", field: piece, "content": None},
                            "finish_reason": None,
                        }
                    ]
                },
            )
        for piece in spec.get("content", []):
            self.write_data(
                handler,
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": None,
                        }
                    ]
                },
            )
        if spec.get("error_event") is not None:
            err = spec["error_event"]
            self.write_data(handler, err if isinstance(err, dict) else {"error": {"message": err}})
            if spec.get("done"):
                self.write_data(handler, "[DONE]")
            return
        finish = spec.get("finish_reason", "stop")
        if finish is not None:
            self.write_data(
                handler,
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish,
                        }
                    ]
                },
            )
        usage = spec.get("usage", "default")
        if usage == "default":
            usage = default_usage()
        if usage is not None:
            self.write_data(handler, {"choices": [], "usage": usage})
        if spec.get("done", True):
            self.write_data(handler, "[DONE]")


def slow_cancel_response(handler: BaseHTTPRequestHandler, server: FakeServer) -> None:
    """Send one delta, then stall until the client closes the connection."""

    server.begin_sse(handler)
    server.write_data(
        handler,
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "partial"},
                    "finish_reason": None,
                }
            ]
        },
    )
    # Block for a while; the client should abort after the first delta.
    for _ in range(100):
        time.sleep(0.05)
        try:
            server.write_comment(handler, "keepalive")
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

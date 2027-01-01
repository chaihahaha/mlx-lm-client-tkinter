"""OpenAI-compatible HTTP client with SSE streaming and cancellation.

Works with ``mlx_lm.server`` (including the Qwen4 vision branch of PR #2141)
and any other OpenAI compatible chat completions server (e.g. the mlx-vlm
server) since it only depends on the HTTP protocol.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Union

import requests

from .config import AppConfig, SUPPORTED_PARAMS, api_endpoint

# Params we forward verbatim to the server.  Unknown keys are filtered out by
# config.load_params (and ignored defensively here too).
_FORWARD_KEYS = tuple(k for k in SUPPORTED_PARAMS if k != "seed")


class ChatRequestError(RuntimeError):
    """A request to the server failed (network, HTTP status or protocol)."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        body: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass
class Usage:
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None

    @classmethod
    def from_dict(cls, usage: Mapping[str, Any]) -> "Usage":
        def _int(value: Any) -> Optional[int]:
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value
            return None

        details = usage.get("prompt_tokens_details") or {}
        cached = None
        if isinstance(details, Mapping):
            cached = _int(details.get("cached_tokens"))
        if cached is None:
            # Some OpenAI-compatible servers use prompt_cache_hit_tokens.
            cached = _int(usage.get("prompt_cache_hit_tokens"))
        return cls(
            prompt_tokens=_int(usage.get("prompt_tokens")),
            completion_tokens=_int(usage.get("completion_tokens")),
            total_tokens=_int(usage.get("total_tokens")),
            cached_tokens=cached,
        )


@dataclass
class Delta:
    """One streamed text delta (reasoning and/or content) and finish reason."""

    content: str = ""
    reasoning: str = ""
    reasoning_field: str = "reasoning"
    finish_reason: Optional[str] = None

    def is_empty(self) -> bool:
        return not self.content and not self.reasoning and self.finish_reason is None


StreamItem = Union[Delta, Usage]


class Cancellation:
    """Thread-safe cancellation token that also closes the active response."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._response: Optional[requests.Response] = None

    def is_set(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _attach(self, response: requests.Response) -> None:
        with self._lock:
            self._response = response
            already = self._event.is_set()
        if already:
            try:
                response.close()
            except Exception:
                pass

    def _detach(self) -> None:
        with self._lock:
            self._response = None


def _normalize_error_body(data: Any) -> str:
    if isinstance(data, Mapping):
        err = data.get("error", data)
        if isinstance(err, Mapping):
            msg = err.get("message") or err.get("detail") or err.get("error")
            if msg:
                return str(msg)
            return json.dumps(err, ensure_ascii=False)
        return str(err)
    return str(data)


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str = "",
        api_key: Optional[str] = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url
        self.endpoint = api_endpoint(base_url)
        self.model = model
        self.api_key = api_key
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)

    @classmethod
    def from_config(cls, config: AppConfig) -> "ChatClient":
        return cls(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            connect_timeout=config.connect_timeout,
            read_timeout=config.read_timeout,
        )

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_payload(
        self,
        messages: List[Dict[str, Any]],
        params: Optional[Mapping[str, Any]] = None,
        chat_template_kwargs: Optional[Mapping[str, Any]] = None,
        stream: bool = True,
    ) -> Dict[str, Any]:
        """Build a detached request payload.

        ``messages`` is copied deeply; the caller's (history) objects are never
        shared with or mutated by the request layer.
        """

        payload: Dict[str, Any] = {
            "messages": copy.deepcopy(list(messages)),
            "stream": bool(stream),
        }
        if self.model:
            payload["model"] = self.model
        if stream:
            # mlx-lm.server only sends the usage (and cached_tokens) chunk when
            # include_usage is explicitly true.
            payload["stream_options"] = {"include_usage": True}

        params = params or {}
        for key in _FORWARD_KEYS:
            if key not in params:
                continue
            value = params[key]
            if value is None:
                continue
            payload[key] = value
        if "seed" in params and params["seed"] is not None:
            seed = params["seed"]
            if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
                payload["seed"] = seed

        if chat_template_kwargs:
            kwargs = copy.deepcopy(dict(chat_template_kwargs))
            if kwargs:
                payload["chat_template_kwargs"] = kwargs
        return payload

    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        params: Optional[Mapping[str, Any]] = None,
        chat_template_kwargs: Optional[Mapping[str, Any]] = None,
        cancellation: Optional[Cancellation] = None,
    ) -> Iterator[StreamItem]:
        """Yield :class:`Delta` and :class:`Usage` items from the SSE stream."""

        cancellation = cancellation or Cancellation()
        if cancellation.is_set():
            return
        payload = self.build_payload(
            messages, params=params, chat_template_kwargs=chat_template_kwargs
        )
        timeout = (self.connect_timeout, self.read_timeout)
        response: Optional[requests.Response] = None
        try:
            try:
                response = requests.post(
                    self.endpoint,
                    json=payload,
                    headers=self._headers(),
                    stream=True,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                if cancellation.is_set():
                    return
                raise ChatRequestError(f"无法连接服务器 {self.endpoint}: {exc}") from exc
            cancellation._attach(response)

            if response.status_code >= 400:
                body = self._read_error_body(response)
                raise ChatRequestError(
                    f"服务器返回 HTTP {response.status_code}: {body}",
                    status_code=response.status_code,
                    body=body,
                )

            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type.startswith("application/json"):
                # Not a stream: either an error or a non-streaming reply.
                try:
                    data = response.json()
                except ValueError as exc:
                    raise ChatRequestError(f"服务器返回了无法解析的 JSON: {exc}") from exc
                if isinstance(data, Mapping) and data.get("error"):
                    raise ChatRequestError(_normalize_error_body(data))
                yield from self._events_from_nonstream(data)
                if cancellation.is_set():
                    return
                return

            line_iter = response.iter_lines(decode_unicode=False)
            while True:
                if cancellation.is_set():
                    return
                try:
                    raw_line = next(line_iter)
                except StopIteration:
                    break
                if cancellation.is_set():
                    return
                if raw_line is None:
                    continue
                line = (
                    raw_line.decode("utf-8", "replace")
                    if isinstance(raw_line, (bytes, bytearray))
                    else raw_line
                )
                line = line.rstrip("\r")
                if not line:
                    continue
                if line.startswith(":"):
                    # SSE comment, mlx-lm sends ": keepalive x/y" while
                    # prefilling a long prompt.
                    continue
                if not line.startswith("data:"):
                    # e.g. "event: ..." lines; ignore.
                    continue
                data_str = line[len("data:") :].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    raise ChatRequestError(
                        f"无法解析服务器的流式 JSON: {data_str[:200]!r}"
                    ) from exc
                if isinstance(data, Mapping) and data.get("error"):
                    raise ChatRequestError(_normalize_error_body(data))
                if not isinstance(data, Mapping):
                    continue

                usage = data.get("usage")
                if isinstance(usage, Mapping):
                    yield Usage.from_dict(usage)

                choices = data.get("choices") or []
                for choice in choices:
                    if not isinstance(choice, Mapping):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, Mapping):
                        delta = {}
                    content = delta.get("content")
                    if not isinstance(content, str):
                        content = ""
                    reasoning = ""
                    reasoning_field = "reasoning"
                    for key in ("reasoning_content", "reasoning"):
                        value = delta.get(key)
                        if isinstance(value, str) and value:
                            reasoning = value
                            reasoning_field = key
                            break
                    finish_reason = choice.get("finish_reason")
                    if not isinstance(finish_reason, str):
                        finish_reason = None
                    if content or reasoning or finish_reason:
                        yield Delta(
                            content=content,
                            reasoning=reasoning,
                            reasoning_field=reasoning_field,
                            finish_reason=finish_reason,
                        )
        except Exception as exc:
            if cancellation.is_set():
                return
            if isinstance(exc, ChatRequestError):
                raise
            if isinstance(exc, requests.RequestException):
                raise ChatRequestError(f"与服务器通信失败: {exc}") from exc
            if isinstance(exc, (OSError, ValueError, RuntimeError)):
                raise ChatRequestError(f"读取服务器响应失败: {exc}") from exc
            raise
        finally:
            cancellation._detach()
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    def _read_error_body(self, response: requests.Response) -> str:
        try:
            text = response.text.strip()
        except Exception:
            return "(无法读取错误响应)"
        if not text:
            return "(空响应)"
        try:
            data = json.loads(text)
            msg = _normalize_error_body(data)
            return msg[:2000]
        except Exception:
            return text[:2000]

    def _events_from_nonstream(self, data: Any) -> Iterator[StreamItem]:
        if not isinstance(data, Mapping):
            raise ChatRequestError("服务器返回了非预期的响应格式")
        usage = data.get("usage")
        if isinstance(usage, Mapping):
            yield Usage.from_dict(usage)
        choices = data.get("choices") or []
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message") or {}
            if not isinstance(message, Mapping):
                message = {}
            content = message.get("content")
            content = content if isinstance(content, str) else ""
            reasoning = ""
            reasoning_field = "reasoning"
            for key in ("reasoning_content", "reasoning"):
                value = message.get(key)
                if isinstance(value, str) and value:
                    reasoning = value
                    reasoning_field = key
                    break
            finish_reason = choice.get("finish_reason")
            finish_reason = finish_reason if isinstance(finish_reason, str) else None
            if content or reasoning or finish_reason:
                yield Delta(
                    content=content,
                    reasoning=reasoning,
                    reasoning_field=reasoning_field,
                    finish_reason=finish_reason,
                )


def format_usage(
    usage: Optional[Usage],
    elapsed: Optional[float] = None,
    ttft: Optional[float] = None,
) -> str:
    """Human readable usage / cache-hit / speed summary."""

    parts: List[str] = []
    if usage is not None:
        if usage.prompt_tokens is not None:
            parts.append(f"prompt {usage.prompt_tokens:,}")
        if usage.cached_tokens is not None:
            if usage.prompt_tokens:
                ratio = usage.cached_tokens / usage.prompt_tokens * 100.0
                parts.append(
                    f"cached {usage.cached_tokens:,}/{usage.prompt_tokens:,} ({ratio:.1f}%)"
                )
            else:
                parts.append(f"cached {usage.cached_tokens:,} tokens")
        if usage.completion_tokens is not None:
            parts.append(f"gen {usage.completion_tokens:,}")
        if (
            usage.completion_tokens is not None
            and elapsed is not None
            and elapsed > 0
        ):
            gen_time = elapsed - (ttft or 0.0)
            if gen_time <= 0:
                gen_time = elapsed
            parts.append(f"{usage.completion_tokens / gen_time:.1f} tok/s")
    if ttft is not None:
        parts.append(f"ttft {ttft:.2f}s")
    if elapsed is not None:
        parts.append(f"{elapsed:.2f}s")
    return " · ".join(parts) if parts else "无 usage 信息"

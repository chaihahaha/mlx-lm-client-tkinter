"""Conversation state with an append-only, cache-safe message history.

The server (mlx-lm) caches KV prefixes purely by token ids.  Any change to an
already sent message - or to settings that influence the chat template output
(system prompt, ``chat_template_kwargs``) - invalidates the cached prefix.

Therefore :class:`Conversation`:

* stores every message as a private deep copy and only ever appends new ones;
* never edits or normalizes messages that were already sent (including image
  data URLs and assistant ``reasoning`` / ``reasoning_content`` fields);
* freezes template-affecting settings (:class:`ConversationSettings`) for the
  lifetime of the conversation;
* hands out detached snapshots (:meth:`Conversation.snapshot`) so callers and
  the HTTP layer cannot mutate internal state in place.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import ALLOWED_EFFORTS, ConfigError, canonical_json, reasoning_kwargs

HISTORY_FORMAT = "mlx-lm-client-history"
HISTORY_VERSION = 2


class HistoryError(ValueError):
    """Raised when a history file cannot be parsed."""


@dataclass(frozen=True)
class ConversationSettings:
    """Template-affecting settings, immutable for one conversation.

    ``kwargs_json`` holds the *effective* ``chat_template_kwargs`` (already
    merged with the reasoning preset), serialized canonically.
    """

    system_prompt: str = ""
    reasoning_effort: str = "default"
    kwargs_json: str = "{}"

    def __post_init__(self) -> None:
        if self.reasoning_effort not in ALLOWED_EFFORTS:
            raise ConfigError(
                f"reasoning_effort 必须是 {', '.join(ALLOWED_EFFORTS)} 之一"
            )
        try:
            parsed = json.loads(self.kwargs_json)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"chat_template_kwargs 不是合法 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError("chat_template_kwargs 必须是 JSON 对象")

    @classmethod
    def from_raw(
        cls,
        system_prompt: str = "",
        reasoning_effort: str = "default",
        raw_chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "ConversationSettings":
        effective = reasoning_kwargs(raw_chat_template_kwargs, reasoning_effort)
        return cls(
            system_prompt=system_prompt or "",
            reasoning_effort=reasoning_effort,
            kwargs_json=canonical_json(effective),
        )

    @property
    def chat_template_kwargs(self) -> Dict[str, Any]:
        # Fresh copy every time: callers cannot mutate the frozen settings.
        return json.loads(self.kwargs_json)

    def to_history_dict(self) -> Dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "reasoning_effort": self.reasoning_effort,
            "chat_template_kwargs": self.chat_template_kwargs,
        }

    @classmethod
    def from_history_dict(cls, data: Dict[str, Any]) -> "ConversationSettings":
        if not isinstance(data, dict):
            raise HistoryError("history settings 必须是对象")
        raw_kwargs = data.get("chat_template_kwargs", {})
        if raw_kwargs is None:
            raw_kwargs = {}
        if not isinstance(raw_kwargs, dict):
            raise HistoryError("history settings.chat_template_kwargs 必须是对象")
        system_prompt = data.get("system_prompt", "")
        if system_prompt is None:
            system_prompt = ""
        if not isinstance(system_prompt, str):
            raise HistoryError("history settings.system_prompt 必须是字符串")
        effort = data.get("reasoning_effort", "default")
        if effort not in ALLOWED_EFFORTS:
            raise HistoryError(f"history settings.reasoning_effort 无效: {effort!r}")
        try:
            # Idempotent: effective kwargs are passed through the same preset.
            return cls.from_raw(system_prompt, effort, raw_kwargs)
        except ConfigError as exc:
            raise HistoryError(str(exc)) from exc


def _validate_message(message: Any, where: str = "message") -> Dict[str, Any]:
    if not isinstance(message, dict):
        raise HistoryError(f"{where} 必须是 JSON 对象")
    role = message.get("role")
    if not isinstance(role, str) or not role:
        raise HistoryError(f"{where} 缺少合法的 role")
    if "content" not in message:
        raise HistoryError(f"{where} 缺少 content 字段")
    return copy.deepcopy(message)


class Conversation:
    """Append-only conversation with frozen template settings."""

    def __init__(
        self,
        settings: ConversationSettings,
        messages: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> None:
        if not isinstance(settings, ConversationSettings):
            raise TypeError("settings must be ConversationSettings")
        self._settings = settings
        self._messages: Tuple[Dict[str, Any], ...] = tuple(
            _validate_message(m, f"messages[{i}]")
            for i, m in enumerate(messages or [])
        )

    # -- construction -----------------------------------------------------
    @classmethod
    def new(cls, settings: ConversationSettings) -> "Conversation":
        messages: List[Dict[str, Any]] = []
        if settings.system_prompt:
            messages.append({"role": "system", "content": settings.system_prompt})
        return cls(settings, messages)

    # -- read only views --------------------------------------------------
    @property
    def settings(self) -> ConversationSettings:
        return self._settings

    def __len__(self) -> int:
        return len(self._messages)

    @property
    def is_empty(self) -> bool:
        return len(self._messages) == 0

    @property
    def has_user_messages(self) -> bool:
        return any(m.get("role") == "user" for m in self._messages)

    def snapshot(self) -> List[Dict[str, Any]]:
        """Detached deep copy of all stored messages."""
        return [copy.deepcopy(m) for m in self._messages]

    def snapshot_with(self, *extra_messages: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Detached snapshot plus extra (pending) messages appended at the end."""
        result = self.snapshot()
        for i, m in enumerate(extra_messages):
            result.append(_validate_message(m, f"pending[{i}]"))
        return result

    @property
    def prefix_fingerprint(self) -> str:
        """SHA-256 over the canonical JSON of the stored messages."""
        encoded = canonical_json(self.snapshot()).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def last_message(self) -> Optional[Dict[str, Any]]:
        if not self._messages:
            return None
        return copy.deepcopy(self._messages[-1])

    # -- append-only mutation --------------------------------------------
    def append(self, message: Dict[str, Any]) -> None:
        """Append one message; existing messages are never touched."""
        validated = _validate_message(message, "append")
        self._messages = self._messages + (validated,)

    def append_many(self, messages: Iterable[Dict[str, Any]]) -> None:
        for message in messages:
            self.append(message)

    def drop_trailing_assistant(self) -> bool:
        """Remove trailing assistant messages (used for retry/regenerate).

        Only the tail after the last user message is removed, so the prefix
        shared with the previous request is untouched.
        """
        removed = False
        messages = list(self._messages)
        while messages and messages[-1].get("role") == "assistant":
            messages.pop()
            removed = True
        if removed:
            self._messages = tuple(messages)
        return removed

    # -- persistence ------------------------------------------------------
    def to_history_dict(self) -> Dict[str, Any]:
        return {
            "format": HISTORY_FORMAT,
            "version": HISTORY_VERSION,
            "saved_at": time.time(),
            "settings": self._settings.to_history_dict(),
            "messages": self.snapshot(),
        }

    @classmethod
    def from_history_data(
        cls,
        data: Any,
        default_settings: ConversationSettings,
    ) -> "Conversation":
        """Load a v2 history file or migrate a legacy ``{"messages": [...]}`` file."""

        if isinstance(data, dict) and data.get("format") == HISTORY_FORMAT:
            if data.get("version", HISTORY_VERSION) != HISTORY_VERSION:
                raise HistoryError(
                    f"不支持的 history 版本: {data.get('version')!r}"
                )
            settings = ConversationSettings.from_history_dict(
                data.get("settings") or {}
            )
            raw_messages = data.get("messages")
            if not isinstance(raw_messages, list):
                raise HistoryError("history messages 必须是数组")
            return cls(settings, raw_messages)

        # Legacy format: {"messages": [...]} (or plain list).
        if isinstance(data, dict):
            raw_messages = data.get("messages")
            if raw_messages is None and "role" in data:
                raw_messages = [data]
        elif isinstance(data, list):
            raw_messages = data
        else:
            raise HistoryError("无法识别的 history 文件格式")
        if raw_messages is None:
            raw_messages = []
        if not isinstance(raw_messages, list):
            raise HistoryError("history messages 必须是数组")

        messages: List[Dict[str, Any]] = []
        for i, m in enumerate(raw_messages):
            if not isinstance(m, dict):
                raise HistoryError(f"messages[{i}] 必须是 JSON 对象")
            if "role" not in m:
                raise HistoryError(f"messages[{i}] 缺少 role 字段")
            msg = copy.deepcopy(m)
            if "content" not in msg or msg["content"] is None:
                msg["content"] = ""
            messages.append(msg)

        settings = default_settings
        if messages and messages[0].get("role") == "system":
            # The legacy client stored system_sequence as the first message;
            # keep that exact message and mirror it into the frozen settings.
            system_content = messages[0].get("content", "")
            if not isinstance(system_content, str):
                system_content = str(system_content)
            if system_content != default_settings.system_prompt:
                settings = ConversationSettings(
                    system_prompt=system_content,
                    reasoning_effort=default_settings.reasoning_effort,
                    kwargs_json=default_settings.kwargs_json,
                )
        elif settings.system_prompt:
            messages.insert(0, {"role": "system", "content": settings.system_prompt})
        return cls(settings, messages)


def save_history_file(path: str, conversation: Conversation) -> None:
    """Atomically write the v2 history file."""

    payload = conversation.to_history_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    p = Path(path)
    directory = p.parent if str(p.parent) else Path(".")
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".history-", suffix=".tmp", dir=str(directory)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_history_file(
    path: str, default_settings: ConversationSettings
) -> Tuple[Conversation, List[str]]:
    notes: List[str] = []
    p = Path(path)
    if not p.is_file():
        raise HistoryError(f"history 文件不存在: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf8"))
    except json.JSONDecodeError as exc:
        raise HistoryError(f"history 文件不是合法的 JSON: {path}: {exc}") from exc
    conversation = Conversation.from_history_data(data, default_settings)
    is_new = isinstance(data, dict) and data.get("format") == HISTORY_FORMAT
    if not is_new:
        notes.append(
            "检测到旧版 history 文件，已自动迁移；旧记录没有保存 reasoning 字段，"
            "后续请求会按空 reasoning 渲染这些历史回答。"
        )
    return conversation, notes


def make_user_message(
    text: str, attachments: Sequence[Any] = ()
) -> Dict[str, Any]:
    """Build a user message.

    With attachments, content is a list of OpenAI content parts: image parts
    first (in attachment order), then the text part if non-empty.  Qwen4's
    template renders each image part as ``<|vision_start|><|image_pad|>
    <|vision_end|>`` and the processor expects one image per pad token in that
    same order.  Without attachments the content stays a plain string.
    """

    text = "" if text is None else str(text)
    parts: List[Dict[str, Any]] = []
    for attachment in attachments or ():
        parts.append(attachment.to_content_part())
    if parts:
        if text.strip():
            parts.append({"type": "text", "text": text})
        return {"role": "user", "content": parts}
    return {"role": "user", "content": text}


def content_blocks(content: Any) -> List[Tuple[str, str]]:
    """Split OpenAI message content into ordered ("text"|"image_url", value)."""

    if isinstance(content, str):
        return [("text", content)] if content else []
    if content is None:
        return []
    blocks: List[Tuple[str, str]] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                if part:
                    blocks.append(("text", part))
                continue
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text":
                text = part.get("text", "")
                if text:
                    blocks.append(("text", str(text)))
            elif kind in ("image_url", "input_image", "image"):
                url = part.get("image_url", part.get("image"))
                if isinstance(url, dict):
                    url = url.get("url", "")
                if url:
                    blocks.append(("image_url", str(url)))
    elif isinstance(content, dict):
        # Unusual, but avoid crashing on malformed history entries.
        return content_blocks([content])
    return blocks


def assistant_reasoning_text(message: Dict[str, Any]) -> str:
    """Return reasoning text stored on an assistant message, if any."""

    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, list):
            # Qwen4 template also accepts a list of {"type":"text","text":...}.
            chunks = []
            for item in value:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict) and item.get("type") in (None, "text"):
                    chunks.append(str(item.get("text", "")))
            joined = "".join(chunks)
            if joined:
                return joined
    return ""

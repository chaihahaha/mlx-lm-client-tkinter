"""Generation orchestration shared by the GUI and the command line."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

from .client import (
    Cancellation,
    ChatClient,
    Delta,
    Usage,
)


@dataclass
class GenerationResult:
    content: str = ""
    reasoning: str = ""
    reasoning_field: str = "reasoning"
    finish_reason: Optional[str] = None
    usage: Optional[Usage] = None
    elapsed: float = 0.0
    ttft: Optional[float] = None
    canceled: bool = False


def perform_generation(
    client: ChatClient,
    messages: List[Dict[str, Any]],
    params: Optional[Mapping[str, Any]] = None,
    chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    cancellation: Optional[Cancellation] = None,
    on_delta: Optional[Callable[[Delta], None]] = None,
    on_usage: Optional[Callable[[Usage], None]] = None,
) -> GenerationResult:
    """Run one streaming chat completion, accumulating reasoning and content.

    Network/protocol errors raise :class:`~mlx_client.client.ChatRequestError`.
    Ctrl-C or :meth:`Cancellation.cancel` stops generation gracefully and
    returns the partial result with ``canceled=True``.
    """

    cancellation = cancellation or Cancellation()
    result = GenerationResult()
    start = time.monotonic()

    def _mark_first_token() -> None:
        if result.ttft is None:
            result.ttft = time.monotonic() - start

    try:
        for item in client.stream_chat(
            messages,
            params=params,
            chat_template_kwargs=chat_template_kwargs,
            cancellation=cancellation,
        ):
            if isinstance(item, Usage):
                result.usage = item
                if on_usage is not None:
                    on_usage(item)
                continue
            delta: Delta = item
            if delta.reasoning:
                _mark_first_token()
                result.reasoning += delta.reasoning
                if delta.reasoning_field in ("reasoning", "reasoning_content"):
                    result.reasoning_field = delta.reasoning_field
            if delta.content:
                _mark_first_token()
                result.content += delta.content
            if delta.finish_reason:
                result.finish_reason = delta.finish_reason
            if (delta.reasoning or delta.content) and on_delta is not None:
                on_delta(delta)
    except KeyboardInterrupt:
        result.canceled = True
        cancellation.cancel()
    finally:
        result.elapsed = time.monotonic() - start

    if cancellation.is_set():
        result.canceled = True
    return result


def build_assistant_message(result: GenerationResult) -> Optional[Dict[str, Any]]:
    """Build the history message for an assistant reply.

    Returns ``None`` when nothing was generated (e.g. cancelled during
    prefill).  The reasoning text is stored under the exact field name the
    server used (mlx-lm uses ``reasoning``; Qwen4's chat template accepts both
    ``reasoning`` and ``reasoning_content``) so that the next request renders
    identical tokens for this turn.
    """

    if not result.content and not result.reasoning:
        return None
    message: Dict[str, Any] = {"role": "assistant", "content": result.content}
    if result.reasoning:
        field = result.reasoning_field
        if field not in ("reasoning", "reasoning_content"):
            field = "reasoning"
        message[field] = result.reasoning
    return message

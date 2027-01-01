"""Terminal interface (interactive REPL and one-shot ``--prompt`` mode)."""

from __future__ import annotations

import os
import shlex
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from . import images as image_utils
from .chat import build_assistant_message, perform_generation
from .client import ChatClient, ChatRequestError, Delta, format_usage
from .config import AppConfig
from .conversation import (
    Conversation,
    ConversationSettings,
    make_user_message,
    save_history_file,
)


class _StreamPrinter:
    """Print reasoning (dimmed on a TTY) and content deltas."""

    def __init__(self) -> None:
        self.last_kind: Optional[str] = None
        self.tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._dim = "\033[90m" if self.tty else ""
        self._reset = "\033[0m" if self.tty else ""

    def on_delta(self, delta: Delta) -> None:
        if delta.reasoning:
            if self.last_kind == "content":
                sys.stdout.write("\n")
            sys.stdout.write(self._dim + delta.reasoning + self._reset)
            self.last_kind = "reasoning"
            sys.stdout.flush()
        if delta.content:
            if self.last_kind == "reasoning":
                sys.stdout.write("\n")
            sys.stdout.write(delta.content)
            self.last_kind = "content"
            sys.stdout.flush()

    def finish(self) -> None:
        if self.last_kind is not None:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.last_kind = None


def _load_attachments(paths: Sequence[str]) -> List[image_utils.Attachment]:
    attachments: List[image_utils.Attachment] = []
    for path in paths:
        attachments.append(image_utils.Attachment.from_path(os.path.expanduser(path)))
    return attachments


def _stats_line(result) -> str:
    stats = format_usage(result.usage, result.elapsed, result.ttft)
    if result.canceled:
        stats = "已停止 · " + stats
    if result.finish_reason == "length":
        stats += " · 达到 max_tokens 上限"
    return f"[{stats}]"


def _settings_for_new_conversation(config: AppConfig) -> ConversationSettings:
    return ConversationSettings.from_raw(
        config.system_prompt, config.reasoning_effort, config.chat_template_kwargs
    )


def run_cli(
    config: AppConfig,
    params: Dict[str, Any],
    conversation: Conversation,
    history_path: Optional[str] = None,
    autosave: bool = True,
    initial_images: Sequence[str] = (),
) -> int:
    client = ChatClient.from_config(config)
    save_path = history_path or None
    pending: List[image_utils.Attachment] = []
    if initial_images:
        try:
            pending.extend(_load_attachments(initial_images))
        except Exception as exc:
            print(f"附加图片失败: {exc}", file=sys.stderr)

    def save_if_needed() -> None:
        nonlocal save_path
        if not autosave or not conversation.has_user_messages:
            return
        if save_path is None:
            save_path = os.path.join(os.getcwd(), f"history-{time.time():.3f}.json")
        try:
            save_history_file(save_path, conversation)
        except OSError as exc:
            print(f"保存历史失败: {exc}", file=sys.stderr)

    print(
        f"MLX 聊天客户端（命令行） · {config.base_url} · "
        f"model: {config.model or '(服务端默认)'} · "
        f"reasoning: {conversation.settings.reasoning_effort}"
    )
    if conversation.has_user_messages:
        print(f"已加载历史：{len(conversation)} 条消息。")
    print(
        "输入消息回车发送；命令：/image PATH... 附加图片，/paste 从剪贴板粘贴图片，"
        "/clear 清空待发送图片，/new 开始新对话，/help，/quit。生成中按 Ctrl-C 停止。"
    )

    while True:
        try:
            raw = input("\n> ")
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue

        line = raw.strip()
        text = ""
        if not line:
            if not pending:
                continue
        elif line in ("/quit", "/exit"):
            break
        elif line == "/help":
            print(
                "/image PATH [PATH...]  附加本地图片到下一轮消息\n"
                "/paste                 从系统剪贴板粘贴图片\n"
                "/clear                 清空待发送图片\n"
                "/new                   开始新对话\n"
                "/quit                  退出"
            )
            continue
        elif line == "/new":
            conversation = Conversation.new(_settings_for_new_conversation(config))
            save_path = None
            pending = []
            print("已开始新对话。")
            continue
        elif line == "/clear":
            pending = []
            print("已清空待发送图片。")
            continue
        elif line.startswith("/image"):
            try:
                parts = shlex.split(line)
            except ValueError as exc:
                print(f"参数解析失败: {exc}")
                continue
            if len(parts) < 2:
                print("用法: /image PATH [PATH...]")
                continue
            added = 0
            for path in parts[1:]:
                try:
                    pending.append(
                        image_utils.Attachment.from_path(os.path.expanduser(path))
                    )
                    added += 1
                except Exception as exc:
                    print(f"附加失败 {path}: {exc}")
            if added:
                print(f"已附加 {added} 张图片，共 {len(pending)} 张。")
            continue
        elif line == "/paste":
            try:
                atts = image_utils.from_clipboard()
            except Exception as exc:
                print(f"读取剪贴板失败: {exc}")
                continue
            if not atts:
                print("剪贴板中没有图片。")
            else:
                pending.extend(atts)
                print(f"已从剪贴板附加 {len(atts)} 张图片，共 {len(pending)} 张。")
            continue
        elif line.startswith("/"):
            print("未知命令，输入 /help 查看帮助。")
            continue
        else:
            text = line

        attachments = list(pending)
        try:
            user_message = make_user_message(text, attachments)
            snapshot = conversation.snapshot_with(user_message)
        except Exception as exc:
            print(f"无法构造消息: {exc}", file=sys.stderr)
            continue
        pending = []

        print(f"{config.user_name}: {text}" if text else f"{config.user_name}:")
        if attachments:
            print(f"  [附带 {len(attachments)} 张图片]")
        sys.stdout.write(f"{config.assistant_name}: ")
        sys.stdout.flush()
        printer = _StreamPrinter()
        try:
            result = perform_generation(
                client,
                snapshot,
                params,
                conversation.settings.chat_template_kwargs,
                on_delta=printer.on_delta,
            )
        except ChatRequestError as exc:
            printer.finish()
            print(f"Error: {exc}", file=sys.stderr)
            # Nothing was sent to history; keep the draft images for a retry.
            pending = attachments + pending
            continue
        printer.finish()
        conversation.append(user_message)
        assistant_message = build_assistant_message(result)
        if assistant_message is not None:
            conversation.append(assistant_message)
        save_if_needed()
        print(_stats_line(result))
    return 0


def run_oneshot(
    config: AppConfig,
    params: Dict[str, Any],
    prompt: str,
    image_paths: Sequence[str] = (),
    conversation: Optional[Conversation] = None,
    history_path: Optional[str] = None,
    autosave: bool = True,
) -> int:
    try:
        attachments = _load_attachments(image_paths)
    except Exception as exc:
        print(f"附加图片失败: {exc}", file=sys.stderr)
        return 1
    if conversation is None:
        conversation = Conversation.new(_settings_for_new_conversation(config))
    if not prompt and not attachments:
        print("需要提供 --prompt 文本或 --image 图片", file=sys.stderr)
        return 2
    user_message = make_user_message(prompt, attachments)
    snapshot = conversation.snapshot_with(user_message)
    client = ChatClient.from_config(config)
    printer = _StreamPrinter()
    try:
        result = perform_generation(
            client,
            snapshot,
            params,
            conversation.settings.chat_template_kwargs,
            on_delta=printer.on_delta,
        )
    except ChatRequestError as exc:
        printer.finish()
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    printer.finish()

    conversation.append(user_message)
    assistant_message = build_assistant_message(result)
    if assistant_message is not None:
        conversation.append(assistant_message)
    if history_path and autosave:
        try:
            save_history_file(history_path, conversation)
        except OSError as exc:
            print(f"保存历史失败: {exc}", file=sys.stderr)
    print(_stats_line(result), file=sys.stderr)
    return 0

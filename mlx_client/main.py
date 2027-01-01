"""Command line entry point, dispatching to the GUI, REPL or one-shot mode."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config import (
    ALLOWED_EFFORTS,
    AppConfig,
    ConfigError,
    canonical_json,
    load_config,
    load_params,
    normalize_base_url,
)
from .conversation import (
    Conversation,
    ConversationSettings,
    HistoryError,
    load_history_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_file(name: str) -> Optional[str]:
    """Find ``name`` in the current directory or next to the entry script."""

    for candidate in (Path.cwd() / name, REPO_ROOT / name):
        if candidate.is_file():
            return str(candidate)
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx_lm_client.py",
        description=(
            "Tkinter / command line chat client for mlx-lm (and any OpenAI "
            "compatible /v1/chat/completions server), with image input and "
            "cache-safe append-only history."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config_file",
        "--config-file",
        dest="config_file",
        metavar="PATH",
        help="配置文件（新格式，或旧版 *.config.txt 自动迁移）",
    )
    parser.add_argument(
        "--param_file",
        "--param-file",
        dest="param_file",
        metavar="PATH",
        help="采样参数 JSON（旧版 *.param.txt 的未知字段会被忽略）",
    )
    parser.add_argument(
        "--history_file",
        "--history-file",
        dest="history_file",
        metavar="PATH",
        help="历史文件（.json；也支持导入旧版 history-*.txt，加载后保存为新格式）",
    )
    parser.add_argument("--base_url", "--base-url", dest="base_url", metavar="URL")
    parser.add_argument("--model", dest="model", metavar="NAME")
    parser.add_argument(
        "--system_prompt", "--system-prompt", dest="system_prompt", metavar="TEXT"
    )
    parser.add_argument(
        "--reasoning_effort",
        "--reasoning-effort",
        dest="reasoning_effort",
        choices=list(ALLOWED_EFFORTS),
    )
    parser.add_argument(
        "--chat_template_kwargs",
        "--chat-template-kwargs",
        dest="chat_template_kwargs",
        metavar="JSON",
        help='传给服务端的 chat_template_kwargs，如 \'{"enable_thinking": false}\'',
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="在终端中交互（不启动 Tkinter 界面）",
    )
    parser.add_argument(
        "--prompt",
        metavar="TEXT",
        help="单轮模式：发送这条消息并打印回答后退出（可配合 --image 使用）",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="PATH",
        help="附加图片（可重复）；--prompt 模式下随该轮发送，--cli 模式下进入待发送列表",
    )
    parser.add_argument(
        "--no_save_history",
        "--no-save-history",
        dest="no_save_history",
        action="store_true",
        help="不自动保存历史（--history_file 显式指定的文件也不回写）",
    )
    return parser


def _apply_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    changes = {}
    if args.base_url is not None:
        changes["base_url"] = normalize_base_url(args.base_url)
    if args.model is not None:
        changes["model"] = args.model
    if args.system_prompt is not None:
        changes["system_prompt"] = args.system_prompt
    if args.reasoning_effort is not None:
        changes["reasoning_effort"] = args.reasoning_effort
    if args.chat_template_kwargs is not None:
        try:
            parsed = json.loads(args.chat_template_kwargs)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"--chat_template_kwargs 不是合法 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError("--chat_template_kwargs 必须是 JSON 对象")
        changes["chat_template_kwargs_json"] = canonical_json(parsed)
    if changes:
        config = dataclasses.replace(config, **changes)
    return config


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config_path = args.config_file
        if config_path is None:
            config_path = _resolve_default_file("config.json")
        config, notes = load_config(config_path)
        config = _apply_overrides(config, args)

        param_path = args.param_file
        if param_path is None:
            param_path = _resolve_default_file("params.json")
        params, param_notes = load_params(param_path)
        notes.extend(param_notes)

        default_settings = ConversationSettings.from_raw(
            config.system_prompt,
            config.reasoning_effort,
            config.chat_template_kwargs,
        )
        history_path: Optional[str] = args.history_file
        if history_path is not None:
            history_path = str(Path(history_path).expanduser())
        if history_path and Path(history_path).is_file():
            conversation, history_notes = load_history_file(
                history_path, default_settings=default_settings
            )
            notes.extend(history_notes)
            # Legacy histories are migrated in memory only; leave the old
            # .txt file untouched and let autosave create a new JSON file.
            if history_notes:
                history_path = None
        else:
            conversation = Conversation.new(default_settings)

        for note in notes:
            print(f"提示: {note}", file=sys.stderr)

        autosave = not args.no_save_history
        if args.prompt is not None:
            from .cli import run_oneshot

            return run_oneshot(
                config,
                params,
                args.prompt,
                image_paths=args.image,
                conversation=conversation,
                history_path=history_path,
                autosave=autosave,
            )
        if args.cli:
            from .cli import run_cli

            return run_cli(
                config,
                params,
                conversation,
                history_path=history_path,
                autosave=autosave,
                initial_images=args.image,
            )

        try:
            from .gui import run_gui
        except Exception as exc:  # pragma: no cover - depends on local tkinter
            print(
                f"错误: 无法加载图形界面 ({type(exc).__name__}: {exc})。"
                "当前环境缺少 tkinter 或 Pillow，可改用 --cli 或 --prompt 模式。",
                file=sys.stderr,
            )
            return 1
        try:
            run_gui(
                config,
                params,
                conversation,
                history_path=history_path,
                notes=notes,
                autosave=autosave,
            )
        except RuntimeError as exc:
            print(
                f"错误: {exc}。没有可用的图形显示时请使用 --cli 或 --prompt 模式。",
                file=sys.stderr,
            )
            return 1
        return 0
    except (ConfigError, HistoryError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

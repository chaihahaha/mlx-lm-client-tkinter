"""Configuration, sampling parameters and chat-template helpers.

The client used to talk to ``/v1/completions`` with a client side Jinja
template.  It now talks to an OpenAI compatible ``/chat/completions``
endpoint so that the *server* applies the model's own chat template and image
processor.  ``load_config`` still understands the old config files and migrates
them on the fly.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"

# Reasoning presets exposed by the UI / CLI.  They are translated into
# ``chat_template_kwargs`` that the Qwen4 template (and compatible templates)
# understand.
ALLOWED_EFFORTS = ("default", "off", "low", "high", "xhigh")

# Parameters accepted by mlx-lm.server (see server.py).  Other keys found in
# legacy params.json files (lm-studio / llama.cpp style) are ignored.
SUPPORTED_PARAMS = (
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "repetition_context_size",
    "presence_penalty",
    "presence_context_size",
    "frequency_penalty",
    "frequency_context_size",
    "xtc_probability",
    "xtc_threshold",
    "logit_bias",
    "stop",
    "seed",
    "logprobs",
    "top_logprobs",
)

# Used when no params file exists at all (same values as the historical
# params.json shipped with this repository).
DEFAULT_PARAMS: Dict[str, Any] = {
    "max_tokens": 16384,
    "temperature": 0.6,
    "top_p": 0.6,
    "top_k": 40,
    "min_p": 0.0,
    "repetition_penalty": 1.18,
}


class ConfigError(ValueError):
    """Raised for invalid config / params files."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def reasoning_kwargs(
    raw_kwargs: Optional[Mapping[str, Any]], reasoning_effort: str
) -> Dict[str, Any]:
    """Return the effective ``chat_template_kwargs`` for a reasoning preset.

    ``raw_kwargs`` are user supplied template kwargs.  ``reasoning_effort`` is
    one of :data:`ALLOWED_EFFORTS`; ``"default"`` leaves the raw kwargs
    untouched.  For Qwen4, ``off`` must be expressed as
    ``enable_thinking=false`` (``reasoning_effort=off`` conflicts with the
    implicit ``enable_thinking=true`` injected by mlx-lm's tokenizer wrapper).
    """

    if reasoning_effort not in ALLOWED_EFFORTS:
        raise ConfigError(
            f"reasoning_effort 必须是 {', '.join(ALLOWED_EFFORTS)} 之一，收到 {reasoning_effort!r}"
        )
    if raw_kwargs is None:
        merged: Dict[str, Any] = {}
    elif isinstance(raw_kwargs, Mapping):
        merged = copy.deepcopy(dict(raw_kwargs))
    else:
        raise ConfigError("chat_template_kwargs 必须是 JSON 对象")

    if reasoning_effort == "off":
        merged.pop("reasoning_effort", None)
        merged["enable_thinking"] = False
    elif reasoning_effort in ("low", "high", "xhigh"):
        merged["enable_thinking"] = True
        merged["reasoning_effort"] = reasoning_effort
    return merged


def normalize_base_url(url: str) -> str:
    """Normalize a user supplied URL into the API base URL (``.../v1``).

    Accepts legacy ``http://host:8080/v1/completions`` as well as new style
    ``http://host:8080/v1`` or bare ``http://host:8080``.
    """

    if not isinstance(url, str) or not url.strip():
        raise ConfigError("base_url 不能为空")
    u = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
            break
    parts = urlsplit(u)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ConfigError(f"base_url 不是合法的 http(s) 地址: {url!r}")
    if parts.path in ("", "/"):
        u = u + "/v1"
    return u


def api_endpoint(base_url: str) -> str:
    return normalize_base_url(base_url) + "/chat/completions"


@dataclass(frozen=True)
class AppConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = ""
    api_key: Optional[str] = None
    system_prompt: str = ""
    user_name: str = "User"
    assistant_name: str = "Assistant"
    reasoning_effort: str = "default"
    chat_template_kwargs_json: str = "{}"
    connect_timeout: float = 10.0
    read_timeout: float = 600.0
    font_size: int = 12

    @property
    def chat_template_kwargs(self) -> Dict[str, Any]:
        value = json.loads(self.chat_template_kwargs_json)
        return value if isinstance(value, dict) else {}

    @property
    def endpoint(self) -> str:
        return api_endpoint(self.base_url)


def _as_str(data: Mapping[str, Any], key: str, default: str) -> str:
    value = data.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ConfigError(f"配置项 {key} 必须是字符串")
    return value


def _as_positive_float(data: Mapping[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"配置项 {key} 必须是正数")
    return float(value)


def load_config(path: Optional[str]) -> Tuple[AppConfig, List[str]]:
    """Load a new or legacy config file.

    Returns ``(config, notes)`` where ``notes`` contains human readable
    migration warnings.  When *path* is ``None`` the defaults are returned.
    """

    notes: List[str] = []
    if not path:
        return AppConfig(), notes
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"配置文件不存在: {path}")
    try:
        raw_text = p.read_text(encoding="utf8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件不是合法的 JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是 JSON 对象: {path}")

    legacy_keys = {
        "chat_template",
        "last_output_prefix",
        "stop_sequence",
        "system_sequence",
        "server_address",
        "char",
        "user",
        "global_chat_history",
    }
    present_legacy = sorted(k for k in legacy_keys if k in data)
    is_legacy = bool(present_legacy) and "base_url" not in data

    raw_base = data.get("base_url")
    if raw_base is None:
        raw_base = data.get("server_address", DEFAULT_BASE_URL)
    if raw_base is None:
        raw_base = DEFAULT_BASE_URL
    if not isinstance(raw_base, str):
        raise ConfigError("base_url / server_address 必须是字符串")
    base_url = normalize_base_url(raw_base)

    system_prompt = _as_str(data, "system_prompt", "")
    if "system_prompt" not in data:
        system_prompt = _as_str(data, "system_sequence", system_prompt)

    user_name = _as_str(data, "user_name", "")
    if "user_name" not in data:
        user_name = _as_str(data, "user", "User")

    assistant_name = _as_str(data, "assistant_name", "")
    if "assistant_name" not in data:
        assistant_name = _as_str(data, "char", "Assistant")

    model = _as_str(data, "model", "")
    api_key = data.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise ConfigError("api_key 必须是字符串或 null")

    reasoning_effort = data.get("reasoning_effort", "default")
    if reasoning_effort is None:
        reasoning_effort = "default"
    if reasoning_effort not in ALLOWED_EFFORTS:
        raise ConfigError(
            f"reasoning_effort 必须是 {', '.join(ALLOWED_EFFORTS)} 之一，收到 {reasoning_effort!r}"
        )

    raw_kwargs = data.get("chat_template_kwargs", {})
    if raw_kwargs is None:
        raw_kwargs = {}
    if not isinstance(raw_kwargs, dict):
        raise ConfigError("chat_template_kwargs 必须是 JSON 对象")
    # Validate eagerly (also rejects invalid raw reasoning_effort presets only
    # via template at runtime; here we just ensure JSON-serializable).
    kwargs_json = canonical_json(raw_kwargs)

    connect_timeout = _as_positive_float(data, "connect_timeout", 10.0)
    read_timeout = _as_positive_float(data, "read_timeout", 600.0)

    font_size = data.get("font_size", 12)
    if isinstance(font_size, bool) or not isinstance(font_size, int):
        raise ConfigError("font_size 必须是整数")
    font_size = max(8, min(40, font_size))

    if is_legacy:
        notes.append(
            "检测到旧版配置格式（客户端模板 + /v1/completions）。已自动迁移到 "
            "/v1/chat/completions：服务端将使用模型自带的聊天模板，"
            "system_sequence 作为 system prompt，旧字段 "
            f"{', '.join(present_legacy)} 中不需要的字段已忽略。"
        )

    cfg = AppConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        system_prompt=system_prompt,
        user_name=user_name or "User",
        assistant_name=assistant_name or "Assistant",
        reasoning_effort=reasoning_effort,
        chat_template_kwargs_json=kwargs_json,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        font_size=font_size,
    )
    return cfg, notes


def filter_params(raw: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Keep only parameters understood by mlx-lm.server."""

    params: Dict[str, Any] = {}
    ignored: List[str] = []
    for key, value in raw.items():
        if key not in SUPPORTED_PARAMS:
            ignored.append(str(key))
            continue
        if value is None:
            continue
        if key == "seed":
            # -1 was the "random seed" sentinel in the old params.json files.
            if isinstance(value, int) and not isinstance(value, bool) and value < 0:
                continue
        params[key] = value
    return params, ignored


def load_params(path: Optional[str]) -> Tuple[Dict[str, Any], List[str]]:
    """Load a params file (legacy or new) and filter unsupported keys."""

    notes: List[str] = []
    if not path:
        return dict(DEFAULT_PARAMS), notes
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"参数文件不存在: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"参数文件不是合法的 JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"参数文件顶层必须是 JSON 对象: {path}")
    params, ignored = filter_params(data)
    if ignored:
        preview = ", ".join(ignored[:8])
        more = " ..." if len(ignored) > 8 else ""
        notes.append(
            f"参数文件中有 {len(ignored)} 个 mlx-lm server 不支持的旧字段已忽略: {preview}{more}"
        )
    if "max_tokens" in params:
        value = params["max_tokens"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError("max_tokens 必须是正整数")
    if "seed" in params:
        value = params["seed"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError("seed 必须是整数")
    return params, notes

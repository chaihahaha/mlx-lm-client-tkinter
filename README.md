# mlx-lm-client-tkinter

面向 `mlx-lm`（以及任意 OpenAI 兼容 `/v1/chat/completions` 服务，例如 `mlx-vlm` server）的 Tkinter / 命令行聊天客户端。

本次重构（v0.2.0）的主要变化：

- 不再由客户端用 Jinja 模板拼 `/v1/completions`，改为调用服务端的 `/v1/chat/completions`，让模型自带的聊天模板和视觉处理器处理消息；
- 支持图片输入：Tkinter 界面可选择/粘贴图片，CLI 支持 `/image`、`/paste` 和 `--image`，图片以 `image_url`（base64 data URL）发送；
- 适配 mlx-lm PR #2141（Qwen4 MoE 视觉 / Qwen3.8-Flash-Next）：支持 `image_url` 内容块、`reasoning` / `reasoning_content` 流式字段、`chat_template_kwargs`（`enable_thinking` / `reasoning_effort`）以及 `usage.prompt_tokens_details.cached_tokens` 统计；
- 全新的“只追加、不可变”会话模型，客户端不会原地修改历史消息或模板设置，避免自己造成的 prompt cache miss（见下文）；
- 新增无界面的 CLI / 单轮 `--prompt` 模式（不依赖 tkinter 即可运行），并修复旧版线程更新 UI、组合框、搜索递归、MathJax 配置顺序等缺陷；
- 自动兼容旧版 `config.json` / `params.json` / `history-*.txt`。

## 目录结构

```
mlx_lm_client.py          入口：默认启动 GUI，--cli / --prompt 走终端
mlx_client/
  config.py               配置、采样参数、旧格式迁移、reasoning 预设映射
  conversation.py         只追加会话、冻结的设置、历史读写与旧历史迁移
  images.py               图片附件（原始字节 -> 规范 data URL、缩略图、剪贴板）
  client.py               OpenAI 兼容 HTTP + SSE 客户端（取消、usage 解析）
  chat.py                 流式生成编排（累积 content/reasoning、构造 assistant 消息）
  cli.py                  终端交互 REPL 与单轮模式
  widgets.py              Tk 控件：行号、搜索、右键菜单、LaTeX 浏览器、附件预览条
  gui.py                  Tkinter 主界面
  main.py                 参数解析、配置覆盖、模式分发
tests/                    单元/集成测试（本地假 SSE 服务器，无需真实模型）
config.json / params.json 新格式示例配置
```

## 依赖

- Python 3.10+，`requests`
- Tkinter（Python 标准库；macOS 上系统/conda 的 Python 通常已带）
- Pillow（可选）：界面缩略图、图片尺寸、剪贴板粘贴；缺少 Pillow 时仍可按文件路径附加图片，但无缩略图且不能从剪贴板粘贴

## 服务端准备

### 1) mlx-lm（Qwen4 视觉需要 PR #2141 分支）

截至 2026-12，PyPI 上的 mlx-lm 0.32.2 只对 `muse_spark` 支持图片问答；通用 VLM（含 `Qwen4-35B-A3B-4bit` 的 `qwen4_moe`）的视觉支持在 PR #2141（草稿，叠加在 #2140 上）。按 Qwen4 模型卡说明从 PR head 安装：

```bash
pip install -U git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2141/head
```

启动服务（示例）：

```bash
mlx_lm.server --host 0.0.0.0 --port 8080 \
  --model mlx-community/Qwen4-35B-A3B-4bit \
  --cache-limit-gb 10
```

- PR 合并进正式版后直接 `pip install -U mlx-lm` 即可，客户端无需改动。
- 也可以不在客户端填 `model`（`config.json` 中保持 `"model": ""`），此时请求不发送 `model` 字段。
- mlx-lm server 的 `max_tokens` 默认只有 512，本仓库 `params.json` 显式设为 16384（可在配置中自行调整）。
- Qwen4 的思考模式可用服务端 `--chat-template-config '{"reasoning_effort": "low"}'` 或 `--chat-template-config '{"enable_thinking": false}'` 设置；客户端也会按请求发送 `chat_template_kwargs`，请求里的值会覆盖服务端同名配置。

### 2) mlx-vlm（可选后端，无需改客户端）

`mlx-vlm` 0.8.6 同样提供 OpenAI 兼容 server（`/v1/chat/completions`、SSE、`stream_options.include_usage`、`cached_tokens`、`reasoning`/`reasoning_content`），并包含 `qwen4_moe` 模型实现。启动 mlx-vlm 自带的 OpenAI 兼容服务后，只需把 `config.json` 的 `base_url` 指向它即可（启动参数以所装 mlx-vlm 版本的文档/`--help` 为准）。客户端默认 `reasoning_effort: "default"` 且 `chat_template_kwargs` 为空时不会发送任何额外模板参数，对非 mlx-lm 服务端最安全。

## 运行

以下命令均在仓库根目录执行（任意目录运行 `mlx_lm_client.py` 时，如果当前目录没有 `config.json`/`params.json`，会自动查找仓库目录下的同名文件）：

```bash
# 图形界面（默认）
python mlx_lm_client.py --config_file config.json --param_file params.json

# 终端交互
python mlx_lm_client.py --cli --config_file config.json --param_file params.json

# 单轮问答（可带图片；回答打印到 stdout，统计打印到 stderr）
python mlx_lm_client.py --prompt "描述这张图片" --image /path/to/a.png
python mlx_lm_client.py --prompt "" --image /path/to/a.png   # 纯图片一轮
```

常用命令行覆盖项（优先于配置文件）：

- `--base_url URL` / `--base-url URL`：支持 `http://host:8080`、`http://host:8080/v1`、旧版 `.../v1/completions`，统一规范化到 `/v1/chat/completions`
- `--model NAME`
- `--system_prompt TEXT`
- `--reasoning_effort {default,off,low,high,xhigh}`
- `--chat_template_kwargs JSON`（如 `'{"enable_thinking": false}'`）
- `--history_file PATH` / `--history-file PATH`：加载历史（`.json`；旧版 `history-*.txt` 可迁移）
- `--image PATH`：可重复；配合 `--prompt` 随该轮发送，配合 `--cli` 进入待发送列表
- `--no_save_history` / `--no-save-history`：不自动保存，也不回写 `--history_file`
- `--cli`、`--prompt TEXT`、`--version`

退出码：`0` 成功；`1` 请求/图片错误；`2` 配置、参数或历史文件错误/用法错误。

### 图形界面操作

- 工具栏：`Attach Image`（可多选）、`Paste Image`（从剪贴板）、`New Chat`、`Open History`、`Stop`、`Send (Shift+Return)`、`Reasoning` 下拉框
- 输入框：`Shift+Return` 或 `Command+Return` 发送；普通回车换行；`Esc` 停止生成；`Ctrl/Cmd+N` 新对话
- 附件区显示缩略图、文件名、尺寸和删除按钮；未发送的图片只属于下一轮消息，发送成功后清空，发送失败会恢复草稿文本与图片
- 菜单 `File`：新建、打开历史、另存为、退出；首次发送后自动保存为 `history-<时间戳>.json`（可用 `--history_file` 指定）
- 文本区：行号、`Ctrl/Cmd+F` 搜索、`Ctrl/Cmd+G` 下一个、右键复制/粘贴/`Render LaTeX`（用浏览器 MathJax 渲染选中公式）、`Ctrl/Cmd+滚轮` 缩放字体、`Ctrl+Shift+Tab` 在对话区与输入区切换
- 正在生成时仍可在输入框起草下一条消息，也可以继续附加下一轮的图片

### CLI 交互命令

| 命令 | 作用 |
| --- | --- |
| `/image PATH [PATH...]` | 附加本地图片到下一轮消息（仅发送一次） |
| `/paste` | 从系统剪贴板读取图片 |
| `/clear` | 清空待发送图片 |
| `/new` | 用当前配置开始新对话 |
| `/help` | 显示帮助 |
| `/quit` / `/exit` | 退出 |

生成过程中按 `Ctrl-C` 停止；已生成的部分回答和用户消息会保留在会话中。

## 配置 `config.json`

新格式（字段全部有默认值）：

```json
{
  "base_url": "http://10.10.10.88:8080/v1",
  "model": "",
  "api_key": null,
  "system_prompt": "",
  "user_name": "User",
  "assistant_name": "Assistant",
  "reasoning_effort": "default",
  "chat_template_kwargs": {},
  "connect_timeout": 10.0,
  "read_timeout": 600.0,
  "font_size": 12
}
```

`params.json` 只保留 mlx-lm server 支持的采样参数（`max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`/`repetition_context_size`, `presence_penalty`/`presence_context_size`, `frequency_penalty`/`frequency_context_size`, `xtc_probability`, `xtc_threshold`, `logit_bias`, `stop`, `seed`, `logprobs`, `top_logprobs`）；其他旧字段会被忽略并给出提示，`seed: -1` 视为“随机种子”而不发送。

### 旧格式自动迁移

- 旧版配置（含 `server_address`、`system_sequence`、`stop_sequence`、`last_output_prefix`、`chat_template`、`char`、`user` 等且没有 `base_url`）：
  - `server_address` -> `base_url`（`.../v1/completions` 自动规范化为 `.../v1`）
  - `system_sequence` -> `system_prompt`
  - `user` / `char` -> `user_name` / `assistant_name`
  - 旧的客户端 Jinja 模板、停止串、输出前缀不再需要，会被忽略并提示；聊天模板由服务端使用模型自带模板
- 旧版参数文件：未知字段忽略并提示，`stream` 由客户端固定使用流式。
- 旧版历史 `{"messages": [...]}`（或消息数组）：
  - 若第一条是 `system`，保留该消息内容并同步到当前会话的冻结设置，不会重复插入 system；
  - 若没有 system 而当前配置有 `system_prompt`，在开头补一条；
  - 旧历史若缺少 `content` 会补为空字符串；旧回答没有保存 `reasoning`，迁移后会按“空思考”渲染；
  - 迁移只在内存中进行，不会覆盖旧 `.txt` 历史文件，后续自动保存到新的 `.json` 文件。

### reasoning 预设与 Qwen4 模板

`reasoning_effort` 取值：

| 值 | 发送的 `chat_template_kwargs` |
| --- | --- |
| `default` | 原样使用 `chat_template_kwargs`（可为空，此时请求不发送该字段） |
| `off` | `enable_thinking=false`，并移除 `reasoning_effort`（避免 Qwen4 模板中 `enable_thinking=true` 与 `reasoning_effort=off` 冲突） |
| `low` / `high` / `xhigh` | `enable_thinking=true` + `reasoning_effort=<级别>` |

`reasoning_effort` 和 `chat_template_kwargs` 会改变模板开头（system 头部），因此在 GUI 中对话已有用户消息时修改 `Reasoning` 下拉框会提示并**开始新对话**；取消则恢复原值。

## 图片输入

- 支持的格式：PNG / JPEG / WebP / GIF / BMP / TIFF（MIME 按图片内容识别，不依赖扩展名；有 Pillow 时还会校验图片可解码并记录宽高）。
- 附加图片只保存一份不可变的规范数据：`data:<mime>;base64,<原始字节>`。请求中图片部分在文本之前，按附加顺序排列：`[{"type":"image_url","image_url":{"url":"..."}}, {"type":"text","text":"..."}]`；图片与空文本一起发送时不会生成多余的空 text 部分。
- 原始图片字节不会被重新编码（不做缩放/转码）；历史文件保存的是同一个 data URL 字符串，重新打开历史后发送的字节保持不变。
- 注意：图片以 base64 存进历史 JSON，历史文件会明显变大；图片进入上下文会消耗较多 token（由服务端处理器按 patch 数计算），请按模型上下文上限控制数量/分辨率。

## 缓存安全设计（不因客户端原地修改前缀而 cache miss）

mlx-lm 的 prompt cache 只按 token 序列匹配前缀（视觉模型还会按图片 URL 字符串的 sha256 生成图像缓存键）。本项目的保证：

1. **只追加、不可变的消息历史**：`Conversation` 内部保存每条消息的深拷贝，只提供 `append`；调用方传入的消息之后再被修改、或修改 `snapshot()` 返回的快照，都不会影响会话内部状态。每次请求用 `snapshot_with()` 生成全新的深拷贝列表。
2. **模板设置冻结**：`ConversationSettings`（`system_prompt`、`reasoning_effort`、有效的 `chat_template_kwargs`）是冻结的，且随会话一起持久化。同一会话内不会改变 system 头部，也不会每轮重复插入 system 消息。要改模板设置必须显式新开对话（GUI 会确认）。
3. **回答原样保存**：流式累积的 assistant `content` 与 `reasoning` / `reasoning_content` 文本不裁剪、不改写、不合并空格，并保留服务端使用的字段名（mlx-lm 用 `reasoning`，部分服务端用 `reasoning_content`），下次请求模板渲染该轮时使用的字符串与收到的一致。空的 reasoning 不会伪造字段。
4. **图片 URL 字节级稳定**：同一附件只编码一次 data URL；请求构造、历史保存/加载、后续轮次都复用完全相同的字符串（不做重新 base64、不改 MIME、不改顺序）。测试中对连续请求的 JSON 消息前缀做了逐字节比较。
5. **请求层再次深拷贝**：`ChatClient.build_payload()` 深拷贝消息和 `chat_template_kwargs`，并过滤采样参数；修改采样参数（`temperature`、`max_tokens` 等）不会触碰消息前缀。
6. **可观测**：每轮结束状态栏/CLI 统计显示 `prompt tokens · cached cached/prompt (百分比) · gen · tok/s · ttft · 耗时`（读取 `usage.prompt_tokens_details.cached_tokens`，兼容 `prompt_cache_hit_tokens`），可以直接验证缓存命中率。

客户端之外的缓存条件（无法由客户端单方面保证）：

- 服务端 prompt cache 仍有该前缀（容量满、`--cache-limit-gb` 淘汰、服务重启、会话切换模型/模板都会导致未命中）；
- 服务端聊天模板参数一致（包括不要同时用 `--chat-template-config` 在服务端改变全局模板设置）；
- 如果 Qwen4 模板使用 `preserve_thinking=false`，历史中较早轮次的 reasoning 会被模板丢弃，从而在较早轮次处开始失配；保持默认 `preserve_thinking=true` 才能保留完整思考前缀；
- 不要手动编辑历史 JSON 里已发送的前缀内容（包括图片 data URL 或 reasoning 文本），否则下一次请求自然会从前缀变化处失配。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试不需要真实模型：使用本地脚本化的假 SSE 服务器覆盖配置/参数迁移、模板预设、图片 data URL 稳定性、会话不可变与历史往返、SSE 解析与取消、HTTP/SSE 错误、单轮/交互 CLI 子进程、Tkinter GUI 冒烟（收发、图片、错误恢复、切换 reasoning 新开对话、搜索）以及“连续多轮 + 保存重载后请求消息前缀逐字节一致”的端到端缓存安全断言。无图形显示环境会自动跳过 GUI 测试。

## mlx-vlm 还是 mlx-lm？

结论：**客户端不绑死任何一个 Python 库，继续只依赖 OpenAI 兼容的 HTTP 协议**；当前默认推荐 mlx-lm PR #2141 分支，`mlx-vlm` server 作为随时可切换的后备，而不是把客户端重写成 mlx-vlm Python API。

理由：

- **协议层足够稳定**：两者都提供 `/v1/chat/completions`、SSE、`include_usage`、`cached_tokens`、`reasoning`/`reasoning_content`。本客户端的图片格式、reasoning 处理、缓存安全逻辑在两者上都适用，只需改 `base_url`。
- **mlx-lm PR #2141 分支**：与官方 `mlx_lm.server` 的 prompt cache / 视觉缓存语义、Qwen4 模板参数完全一致，依赖轻；缺点是合并进度慢、分支安装（git URL）且是草稿 PR，需要固定提交/分支并关注合并状态；合并后改回正式版安装即可。
- **mlx-vlm 0.8.6**：视觉模型覆盖更广、支持 `qwen4_moe` / `qwen4_text` 等 100+ 架构，且已有功能丰富的 server（含 prompt cache、聚类等）；但依赖较重（要求 Python ≥3.10、mlx ≥0.32.4、transformers ≥5.14.0，还有 opencv、llguidance 等），server 代码体量大、发布节奏快（周更），API/行为变化可能更频繁。若使用它，建议固定具体版本，并对图片问答与 `cached_tokens` 做一次回归验证。
- 因此：不把客户端的核心逻辑改写依赖 mlx-vlm 的 Python API（否则每次 mlx-vlm 重构都要跟着改，且 GUI/CLI 也会被其重依赖拖累）。如果 PR #2141 分支暂时有 bug，切换 `base_url` 到 mlx-vlm server 即可；等 PR 合并后优先用官方 mlx-lm，需要更广视觉模型或更强视觉推理时再评估 mlx-vlm。

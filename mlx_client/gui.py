"""Tkinter GUI for the MLX chat client."""

from __future__ import annotations

import io
import os
import queue
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

from . import images as image_utils
from . import widgets
from .chat import GenerationResult, build_assistant_message, perform_generation
from .client import (
    Cancellation,
    ChatClient,
    ChatRequestError,
    Delta,
    Usage,
    format_usage,
)
from .config import ALLOWED_EFFORTS, AppConfig
from .conversation import (
    Conversation,
    ConversationSettings,
    HistoryError,
    assistant_reasoning_text,
    content_blocks,
    load_history_file,
    make_user_message,
    save_history_file,
)


class ChatApp:
    def __init__(
        self,
        root: tk.Tk,
        config: AppConfig,
        params: Dict[str, Any],
        conversation: Conversation,
        history_path: Optional[str] = None,
        notes: Optional[List[str]] = None,
        autosave: bool = True,
        client: Optional[ChatClient] = None,
    ) -> None:
        self.root = root
        self.config = config
        self.params = dict(params)
        self.conversation = conversation
        self.save_path = history_path if history_path else None
        self.autosave_enabled = autosave
        self.client = client or ChatClient.from_config(config)
        self.notes = list(notes or [])

        self.pending_attachments: List[image_utils.Attachment] = []
        self.busy = False
        self._closing = False
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._poll_job: Optional[str] = None
        self._worker: Optional[threading.Thread] = None
        self._cancellation: Optional[Cancellation] = None
        self._pending_user_message: Optional[Dict[str, Any]] = None
        self._pending_input_text: Optional[str] = None
        self._pending_attachments_snapshot: Optional[List[image_utils.Attachment]] = None
        self._turn_start_index: Optional[str] = None
        self._turn_photo_count = 0
        self._assistant_header_index: Optional[str] = None
        self._stream_state: Optional[Dict[str, Any]] = None
        self._photo_refs: List[object] = []
        self._last_usage: Optional[Usage] = None

        self.autoscroll = True
        self._font_size = int(config.font_size)
        self._font_family = "Monospace"
        self._font_initialized = False

        self._build_ui()
        self._apply_font_size(self._font_size, initial=True)
        self._render_conversation()
        self._update_idle_status()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self._poll_job = self.root.after(30, self._poll_queue)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = self.root
        title = "Chat with MLX LLM"
        if self.config.model:
            title += f" — {self.config.model}"
        root.title(title)
        root.geometry("980x740")
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(0, weight=1)

        # Menu bar
        menubar = tk.Menu(root)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="New Chat", accelerator="Ctrl+N", command=self._new_chat)
        filemenu.add_command(label="Open History...", command=self._open_history)
        filemenu.add_command(label="Save History As...", command=self._save_history_as)
        filemenu.add_separator()
        filemenu.add_command(label="Quit", command=self.on_closing)
        menubar.add_cascade(label="File", menu=filemenu)
        root.config(menu=menubar)

        # Transcript + input panes
        self.paned = tk.PanedWindow(root, orient=tk.VERTICAL)
        self.paned.grid(row=0, column=0, sticky="nsew")

        chat_frame = tk.Frame(self.paned)
        chat_frame.grid_rowconfigure(0, weight=1)
        chat_frame.grid_columnconfigure(1, weight=1)
        self.linenumbers = widgets.TextLineNumbers(chat_frame, width=10)
        self.linenumbers.grid(row=0, column=0, sticky="ns")

        self.text_window = widgets.CustomText(
            chat_frame, wrap=tk.WORD, state=tk.DISABLED, undo=False
        )
        self.text_window.tag_configure("highlight", foreground="red")
        self.text_window.tag_configure("reasoning", foreground="#7a7a7a")
        self.text_window.tag_configure("error", foreground="#b00020")
        self.text_window.tag_configure("system_prompt", foreground="#555555")
        self.text_scroll = tk.Scrollbar(
            chat_frame, orient=tk.VERTICAL, command=self.text_window.yview, takefocus=0
        )
        self.text_window.config(yscrollcommand=self.text_scroll.set)
        self.text_window.grid(row=0, column=1, sticky="nsew")
        self.text_scroll.grid(row=0, column=2, sticky="ns")

        self.text_window.bind("<<Change>>", lambda e: self.linenumbers.schedule_redraw())
        self.text_window.bind("<Configure>", lambda e: self.linenumbers.schedule_redraw())
        self.linenumbers.attach(self.text_window)

        input_frame = tk.Frame(self.paned)
        self.user_text_area = widgets.CustomText(
            input_frame, wrap=tk.WORD, height=5, undo=True
        )
        self.user_text_scroll = tk.Scrollbar(
            input_frame, orient=tk.VERTICAL, command=self.user_text_area.yview, takefocus=0
        )
        self.user_text_area.config(yscrollcommand=self.user_text_scroll.set)
        self.user_text_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=1)
        self.user_text_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.paned.add(chat_frame)
        self.paned.add(input_frame)
        self.paned.paneconfigure(chat_frame, stretch="always")
        self.paned.paneconfigure(input_frame, stretch="always")

        # Pending attachment strip
        self.attachment_strip = widgets.AttachmentStrip(root, self._remove_attachment)
        self.attachment_strip.grid(row=1, column=0, sticky="ew", padx=6)

        # Toolbar
        toolbar = tk.Frame(root)
        toolbar.grid(row=2, column=0, sticky="ew", padx=6, pady=4)

        self.attach_button = tk.Button(
            toolbar, text="Attach Image", command=self._attach_images
        )
        self.attach_button.pack(side=tk.LEFT, padx=(0, 4))
        self.paste_button = tk.Button(
            toolbar, text="Paste Image", command=self._paste_image
        )
        self.paste_button.pack(side=tk.LEFT, padx=(0, 4))
        self.new_button = tk.Button(toolbar, text="New Chat", command=self._new_chat)
        self.new_button.pack(side=tk.LEFT, padx=(0, 4))
        self.open_button = tk.Button(
            toolbar, text="Open History", command=self._open_history
        )
        self.open_button.pack(side=tk.LEFT, padx=(0, 4))

        self.stop_button = tk.Button(
            toolbar, text="Stop", command=self._stop_generation, state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.RIGHT, padx=(4, 0))
        self.send_button = tk.Button(
            toolbar, text="Send (Shift+Return)", command=self._on_send
        )
        self.send_button.pack(side=tk.RIGHT, padx=(4, 0))

        self.effort_var = tk.StringVar(
            value=self.conversation.settings.reasoning_effort
        )
        self.effort_combo = ttk.Combobox(
            toolbar,
            textvariable=self.effort_var,
            values=list(ALLOWED_EFFORTS),
            state="readonly",
            width=9,
        )
        self.effort_combo.bind("<<ComboboxSelected>>", self._on_effort_selected)
        self.effort_combo.pack(side=tk.RIGHT, padx=(2, 8))
        tk.Label(toolbar, text="Reasoning:").pack(side=tk.RIGHT, padx=(8, 0))

        # Status bar
        self.status_var = tk.StringVar(value="")
        self.status_label = tk.Label(
            root, textvariable=self.status_var, anchor="w", justify=tk.LEFT
        )
        self.status_label.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 4))

        # Bindings common to both text widgets
        for widget in (self.text_window, self.user_text_area):
            widget.bind("<Control-f>", self._on_search)
            widget.bind("<Command-f>", self._on_search)
            widget.bind("<Control-g>", self._on_search_next)
            widget.bind("<Command-g>", self._on_search_next)
            widget.bind("<Control-Shift-Tab>", self._switch_text_areas)
            widget.bind("<Control-MouseWheel>", self._on_font_zoom)
            widget.bind("<Command-MouseWheel>", self._on_font_zoom)
            widget.bind("<Button-2>", widgets.show_context_menu)
            widget.bind("<Button-3>", widgets.show_context_menu)

        self.user_text_area.bind("<Shift-Return>", self._on_send_event)
        self.user_text_area.bind("<Command-Return>", self._on_send_event)

        # Autoscroll handling
        self.text_window.bind("<MouseWheel>", self._disable_autoscroll)
        self.text_window.bind("<Up>", self._disable_autoscroll)
        self.text_window.bind("<Prior>", self._disable_autoscroll)
        self.text_scroll.bind("<ButtonPress>", self._disable_autoscroll)

        root.bind("<Escape>", self._on_escape)
        root.bind("<Control-n>", self._new_chat_event)
        root.bind("<Command-n>", self._new_chat_event)

    # -------------------------------------------------------------- fonts
    def _apply_font_size(self, size: int, initial: bool = False) -> None:
        size = max(8, min(40, int(size)))
        self._font_size = size
        if not self._font_initialized:
            try:
                actual = tkfont.Font(font=self.text_window.cget("font")).actual()
                self._font_family = actual.get("family", "Monospace")
            except Exception:
                self._font_family = "Monospace"
            self._font_initialized = True
        font_spec = (self._font_family, size)
        try:
            self.text_window.configure(font=font_spec)
            self.user_text_area.configure(font=font_spec)
            self.text_window.tag_configure(
                "highlight", font=(self._font_family, size, "bold")
            )
            self.text_window.tag_configure(
                "reasoning", font=(self._font_family, size, "italic")
            )
            self.text_window.tag_configure("error", font=font_spec)
            self.text_window.tag_configure("system_prompt", font=font_spec)
            self.linenumbers.font.configure(
                family="Monospace", size=max(8, size - 1)
            )
            self.linenumbers.schedule_redraw()
        except tk.TclError:
            pass

    def _on_font_zoom(self, event: tk.Event):
        step = 1 if getattr(event, "delta", 0) > 0 else -1
        self._apply_font_size(self._font_size + step)
        return "break"

    # ---------------------------------------------------------- transcript
    def _display_name(self, role: str) -> str:
        if role == "user":
            return self.config.user_name
        if role == "assistant":
            return self.config.assistant_name
        if role == "system":
            return "system"
        return role

    def _insert_transcript(self, text: str, tag: Optional[str] = None) -> None:
        if not text:
            return
        tw = self.text_window
        try:
            tw.config(state=tk.NORMAL)
            if tag:
                tw.insert(tk.END, text, tag)
            else:
                tw.insert(tk.END, text)
            tw.config(state=tk.DISABLED)
            if self.autoscroll:
                tw.see(tk.END)
            else:
                if tw.yview()[1] >= 0.999:
                    self.autoscroll = True
        except tk.TclError:
            pass

    def _delete_transcript_from(self, index: str) -> None:
        tw = self.text_window
        try:
            tw.config(state=tk.NORMAL)
            tw.delete(index, tk.END)
            tw.config(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _insert_message_header(self, role: str) -> None:
        self._insert_transcript(f"\n{self._display_name(role)}: ", "highlight")

    def _insert_thumbnail(self, url: str, max_size=(220, 220)) -> bool:
        if widgets.ImageTk is None or image_utils.Image is None:
            return False
        try:
            _mime, data = image_utils.parse_data_url(url)
            img = image_utils.Image.open(io.BytesIO(data))
            img.load()
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
            img.thumbnail(max_size, image_utils.Image.Resampling.LANCZOS)
            photo = widgets.ImageTk.PhotoImage(img)
        except Exception:
            return False
        tw = self.text_window
        try:
            tw.config(state=tk.NORMAL)
            tw.image_create(tk.END, image=photo)
            tw.config(state=tk.DISABLED)
            self._photo_refs.append(photo)
            if self.autoscroll:
                tw.see(tk.END)
            return True
        except tk.TclError:
            return False

    def _render_content_blocks(self, content: Any, role: str) -> None:
        for kind, value in content_blocks(content):
            if kind == "text":
                tag = "system_prompt" if role == "system" else None
                self._insert_transcript(value, tag)
            elif kind == "image_url":
                if self._insert_thumbnail(value):
                    self._insert_transcript("\n")
                else:
                    self._insert_transcript("[image]\n")

    def _render_message(self, message: Dict[str, Any]) -> None:
        role = str(message.get("role", ""))
        self._insert_message_header(role)
        content = message.get("content")
        if role == "assistant":
            reasoning = assistant_reasoning_text(message)
            if reasoning:
                self._insert_transcript(reasoning, "reasoning")
                if content_blocks(content):
                    self._insert_transcript("\n")
        self._render_content_blocks(content, role)

    def _render_conversation(self) -> None:
        try:
            self.text_window.config(state=tk.NORMAL)
            self.text_window.delete("1.0", tk.END)
            self.text_window.config(state=tk.DISABLED)
        except tk.TclError:
            pass
        self._photo_refs = []
        self._stream_state = None
        self._assistant_header_index = None
        self.autoscroll = True
        for message in self.conversation.snapshot():
            self._render_message(message)
        try:
            self.text_window.see(tk.END)
            self.linenumbers.schedule_redraw()
        except tk.TclError:
            pass

    # ----------------------------------------------------------- streaming
    def _begin_assistant_stream_ui(self) -> None:
        self._assistant_header_index = self.text_window.index("end-1c")
        self._insert_message_header("assistant")
        self._stream_state = {"last_kind": None}

    def _append_stream_delta(self, delta: Delta) -> None:
        state = self._stream_state
        if state is None:
            return
        try:
            if delta.reasoning:
                if state["last_kind"] == "content":
                    self._insert_transcript("\n")
                self._insert_transcript(delta.reasoning, "reasoning")
                state["last_kind"] = "reasoning"
            if delta.content:
                if state["last_kind"] == "reasoning":
                    self._insert_transcript("\n")
                self._insert_transcript(delta.content)
                state["last_kind"] = "content"
        except tk.TclError:
            pass

    # ----------------------------------------------------------- commands
    def _on_send_event(self, event=None):
        self._on_send()
        return "break"

    def _on_send(self) -> None:
        if self.busy or self._closing:
            return
        text = self.user_text_area.get("1.0", tk.END).strip()
        attachments = list(self.pending_attachments)
        if not text and not attachments:
            return
        try:
            user_message = make_user_message(text, attachments)
            snapshot = self.conversation.snapshot_with(user_message)
        except Exception as exc:
            messagebox.showerror("Send", f"无法构造消息: {exc}", parent=self.root)
            return

        self._turn_start_index = self.text_window.index("end-1c")
        self._turn_photo_count = len(self._photo_refs)
        self._insert_message_header("user")
        self._render_content_blocks(user_message.get("content"), "user")

        self.user_text_area.delete("1.0", tk.END)
        self.pending_attachments = []
        self.attachment_strip.set_attachments([])

        self._pending_user_message = user_message
        self._pending_input_text = text
        self._pending_attachments_snapshot = attachments

        self._begin_assistant_stream_ui()
        self._set_busy(True)
        self._cancellation = Cancellation()
        cancellation = self._cancellation
        q = self._queue
        client = self.client
        kwargs = self.conversation.settings.chat_template_kwargs
        params = dict(self.params)

        def worker() -> None:
            try:
                result = perform_generation(
                    client,
                    snapshot,
                    params,
                    kwargs,
                    cancellation=cancellation,
                    on_delta=lambda d: q.put(("delta", d)),
                    on_usage=lambda u: q.put(("usage", u)),
                )
                q.put(("done", result))
            except ChatRequestError as exc:
                q.put(("error", str(exc)))
            except Exception as exc:  # pragma: no cover - defensive
                traceback.print_exc()
                q.put(("error", f"{type(exc).__name__}: {exc}"))

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _stop_generation(self) -> None:
        if not self.busy:
            return
        if self._cancellation is not None:
            self._cancellation.cancel()
        try:
            self.stop_button.config(state=tk.DISABLED)
        except tk.TclError:
            pass
        self.status_var.set("正在停止...")

    def _on_escape(self, event=None):
        if self.busy:
            self._stop_generation()
            return "break"
        return None

    def _cancel_poll(self) -> None:
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None

    def _poll_queue(self) -> None:
        self._poll_job = None
        if self._closing:
            return
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "delta":
                    self._append_stream_delta(payload)
                elif kind == "usage":
                    self._last_usage = payload
                elif kind == "done":
                    self._finish_generation(payload)
                elif kind == "error":
                    self._handle_error(str(payload))
        except queue.Empty:
            pass
        except tk.TclError:
            return
        if not self._closing:
            self._poll_job = self.root.after(30, self._poll_queue)

    def _finish_generation(self, result: GenerationResult) -> None:
        if self._stream_state is not None:
            if not result.content and not result.reasoning:
                if self._assistant_header_index is not None:
                    self._delete_transcript_from(self._assistant_header_index)
            else:
                self._insert_transcript("\n")
            self._stream_state = None

        user_message = self._pending_user_message
        if user_message is not None:
            self.conversation.append(user_message)
            assistant_message = build_assistant_message(result)
            if assistant_message is not None:
                self.conversation.append(assistant_message)
            self._autosave()

        parts: List[str] = []
        if result.canceled:
            parts.append("已停止")
        parts.append(format_usage(result.usage, result.elapsed, result.ttft))
        if result.finish_reason == "length":
            parts.append("达到 max_tokens 上限")
        self.status_var.set(" · ".join(parts))

        self._clear_inflight()
        self._set_busy(False)
        try:
            self.user_text_area.focus_set()
        except tk.TclError:
            pass

    def _handle_error(self, message: str) -> None:
        if self._turn_start_index is not None:
            self._delete_transcript_from(self._turn_start_index)
        if len(self._photo_refs) > self._turn_photo_count:
            del self._photo_refs[self._turn_photo_count:]
        self._stream_state = None
        self._assistant_header_index = None
        self._insert_transcript(f"\nError: {message}\n", "error")

        # Restore the failed input so nothing is lost.
        pending_text = self._pending_input_text or ""
        pending_atts = self._pending_attachments_snapshot or []
        if pending_text:
            try:
                current = self.user_text_area.get("1.0", tk.END).strip()
                self.user_text_area.delete("1.0", tk.END)
                if current:
                    self.user_text_area.insert("1.0", pending_text + "\n" + current)
                else:
                    self.user_text_area.insert("1.0", pending_text)
            except tk.TclError:
                pass
        if pending_atts:
            self.pending_attachments = list(pending_atts) + list(self.pending_attachments)
            self.attachment_strip.set_attachments(self.pending_attachments)

        first_line = message.splitlines()[0] if message else "未知错误"
        self.status_var.set("请求失败: " + first_line[:160])
        self._clear_inflight()
        self._set_busy(False)
        try:
            self.user_text_area.focus_set()
        except tk.TclError:
            pass

    def _clear_inflight(self) -> None:
        self._pending_user_message = None
        self._pending_input_text = None
        self._pending_attachments_snapshot = None
        self._cancellation = None
        self._worker = None
        self._assistant_header_index = None
        self._turn_start_index = None

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        try:
            self.send_button.config(state=state)
            self.stop_button.config(state=tk.NORMAL if busy else tk.DISABLED)
            self.new_button.config(state=state)
            self.open_button.config(state=state)
            self.effort_combo.config(state=tk.DISABLED if busy else "readonly")
        except tk.TclError:
            pass
        if busy:
            self.status_var.set("正在生成...")

    # --------------------------------------------------------- attachments
    def _add_attachments(self, new_attachments: List[image_utils.Attachment]) -> None:
        if not new_attachments:
            return
        self.pending_attachments.extend(new_attachments)
        self.attachment_strip.set_attachments(self.pending_attachments)

    def _remove_attachment(self, index: int) -> None:
        if 0 <= index < len(self.pending_attachments):
            del self.pending_attachments[index]
            self.attachment_strip.set_attachments(self.pending_attachments)

    def _attach_images(self) -> None:
        patterns = " ".join("*" + ext for ext in image_utils.SUPPORTED_EXTENSIONS)
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="Attach Image(s)",
            filetypes=[("Images", patterns), ("All files", "*.*")],
        )
        if not paths:
            return
        added: List[image_utils.Attachment] = []
        errors: List[str] = []
        for path in paths:
            try:
                added.append(image_utils.Attachment.from_path(path))
            except Exception as exc:
                errors.append(f"{os.path.basename(path)}: {exc}")
        self._add_attachments(added)
        if errors:
            messagebox.showwarning(
                "Attach Image", "\n".join(errors), parent=self.root
            )

    def _paste_image(self) -> None:
        try:
            attachments = image_utils.from_clipboard()
        except Exception as exc:
            messagebox.showwarning("Paste Image", str(exc), parent=self.root)
            return
        if not attachments:
            messagebox.showinfo("Paste Image", "剪贴板中没有图片", parent=self.root)
            return
        self._add_attachments(attachments)

    # ------------------------------------------------------- conversation
    def _current_config_settings(self) -> ConversationSettings:
        effort = self.effort_combo.get() or self.config.reasoning_effort
        return ConversationSettings.from_raw(
            self.config.system_prompt,
            effort,
            self.config.chat_template_kwargs,
        )

    def _new_chat_event(self, event=None):
        self._new_chat()
        return "break"

    def _new_chat(self, confirm: bool = True) -> None:
        if self.busy:
            return
        if confirm and self.conversation.has_user_messages:
            if not messagebox.askyesno(
                "New Chat",
                "开始新对话？当前对话已自动保存。",
                parent=self.root,
            ):
                return
        try:
            settings = self._current_config_settings()
        except Exception as exc:
            messagebox.showerror("New Chat", str(exc), parent=self.root)
            return
        self._start_new_conversation(settings)

    def _start_new_conversation(self, settings: ConversationSettings) -> None:
        self.conversation = Conversation.new(settings)
        # A new conversation gets a fresh autosave file so the previous
        # history file (if any) is never overwritten.
        self.save_path = None
        self.pending_attachments = []
        self.attachment_strip.set_attachments([])
        self.effort_combo.set(settings.reasoning_effort)
        self._render_conversation()
        self._update_idle_status()
        try:
            self.user_text_area.focus_set()
        except tk.TclError:
            pass

    def _on_effort_selected(self, event=None) -> None:
        new_effort = self.effort_combo.get()
        current = self.conversation.settings.reasoning_effort
        if new_effort == current:
            return
        if self.conversation.has_user_messages:
            ok = messagebox.askyesno(
                "Reasoning Setting",
                "reasoning_effort / chat_template_kwargs 会影响模型聊天模板的开头"
                "（system 头部），\n修改它会改变从第一个 token 开始的前缀，当前对话的"
                "缓存将全部失效。\n\n将使用新设置开始新对话，是否继续？",
                parent=self.root,
            )
            if not ok:
                self.effort_combo.set(current)
                return
        try:
            settings = ConversationSettings.from_raw(
                self.config.system_prompt,
                new_effort,
                self.config.chat_template_kwargs,
            )
        except Exception as exc:
            messagebox.showerror("Reasoning Setting", str(exc), parent=self.root)
            self.effort_combo.set(current)
            return
        self._start_new_conversation(settings)

    def _open_history(self) -> None:
        if self.busy:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Open History",
            filetypes=[("JSON history", "*.json *.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            default_settings = self._current_config_settings()
            conversation, notes = load_history_file(path, default_settings)
        except Exception as exc:
            messagebox.showerror("Open History", str(exc), parent=self.root)
            return
        self.conversation = conversation
        # Legacy histories are migrated in memory; never overwrite the old
        # .txt file in place - autosave creates a fresh JSON history instead.
        self.save_path = None if notes else (path if path else None)
        self.pending_attachments = []
        self.attachment_strip.set_attachments([])
        self.effort_combo.set(conversation.settings.reasoning_effort)
        self._render_conversation()
        message = f"已加载历史: {path}"
        if notes:
            message += f"（{notes[0]}）"
        self.status_var.set(message)

    def _save_history_as(self) -> None:
        if self.busy:
            return
        initial = (
            os.path.basename(self.save_path)
            if self.save_path
            else f"history-{time.time():.3f}.json"
        )
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save History As",
            defaultextension=".json",
            initialfile=initial,
            filetypes=[("JSON history", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            save_history_file(path, self.conversation)
        except OSError as exc:
            messagebox.showerror("Save History", str(exc), parent=self.root)
            return
        self.save_path = path
        self.status_var.set(f"历史已保存: {path}")

    def _autosave(self) -> None:
        if not self.autosave_enabled:
            return
        if not self.conversation.has_user_messages:
            return
        if self.save_path is None:
            self.save_path = os.path.join(
                os.getcwd(), f"history-{time.time():.3f}.json"
            )
        try:
            save_history_file(self.save_path, self.conversation)
        except OSError as exc:
            print(f"保存历史失败: {exc}", file=sys.stderr)
            self.status_var.set(f"保存历史失败: {exc}")

    def _update_idle_status(self) -> None:
        info = f"就绪 · {self.config.base_url}"
        info += f" · model: {self.config.model or '(服务端默认)'}"
        if self.conversation.settings.system_prompt:
            info += " · system prompt 已设置"
        if self.save_path:
            info += f" · history: {os.path.basename(self.save_path)}"
        if self.notes:
            info += " · 已迁移旧版配置/历史(详见终端提示)"
        self.status_var.set(info)

    # ------------------------------------------------------------ misc UI
    def _disable_autoscroll(self, event=None) -> None:
        self.autoscroll = False

    def _switch_text_areas(self, event=None):
        try:
            if self.root.focus_get() == self.user_text_area:
                self.text_window.focus_set()
            else:
                self.user_text_area.focus_set()
        except tk.TclError:
            pass
        return "break"

    def _on_search(self, event=None):
        widget = getattr(event, "widget", None) or self.text_window
        widgets.search_prompt(widget)
        return "break"

    def _on_search_next(self, event=None):
        widget = getattr(event, "widget", None) or self.text_window
        widgets.search_next(widget)
        return "break"

    def on_closing(self) -> None:
        if self.busy:
            if not messagebox.askyesno(
                "Quit", "正在生成回复，确定退出？", parent=self.root
            ):
                return
            if self._cancellation is not None:
                self._cancellation.cancel()
        self._closing = True
        self._cancel_poll()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def run_gui(
    config: AppConfig,
    params: Dict[str, Any],
    conversation: Conversation,
    history_path: Optional[str] = None,
    notes: Optional[List[str]] = None,
    autosave: bool = True,
) -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"无法启动图形界面 (tkinter): {exc}") from exc
    ChatApp(
        root,
        config,
        params,
        conversation,
        history_path=history_path,
        notes=notes,
        autosave=autosave,
    )
    root.mainloop()

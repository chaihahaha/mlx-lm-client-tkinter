"""Tkinter widgets and helpers (line numbers, search, context menu, LaTeX)."""

from __future__ import annotations

import html
import tempfile
import webbrowser
from typing import Callable, List, Optional, Sequence

import tkinter as tk
from tkinter import messagebox, simpledialog
from tkinter import font as tkfont

try:
    from PIL import ImageTk  # type: ignore
except Exception:  # pragma: no cover - Pillow / ImageTk optional
    ImageTk = None  # type: ignore

from . import images as image_utils


# ---------------------------------------------------------------------------
# Clipboard / context menu helpers
# ---------------------------------------------------------------------------

def has_selection(widget: tk.Text) -> bool:
    try:
        widget.get(tk.SEL_FIRST, tk.SEL_LAST)
        return True
    except tk.TclError:
        return False


def selected_text(widget: tk.Text) -> str:
    try:
        return widget.get(tk.SEL_FIRST, tk.SEL_LAST)
    except tk.TclError:
        return ""


def copy_selection(widget: tk.Text) -> None:
    text = selected_text(widget)
    if not text:
        return
    try:
        widget.clipboard_clear()
        widget.clipboard_append(text)
    except tk.TclError:
        pass


def cut_selection(widget: tk.Text) -> None:
    if str(widget.cget("state")) != tk.NORMAL:
        return
    text = selected_text(widget)
    if not text:
        return
    copy_selection(widget)
    widget.delete(tk.SEL_FIRST, tk.SEL_LAST)


def delete_selection(widget: tk.Text) -> None:
    if str(widget.cget("state")) != tk.NORMAL:
        return
    if has_selection(widget):
        widget.delete(tk.SEL_FIRST, tk.SEL_LAST)


def paste_clipboard(widget: tk.Text) -> None:
    if str(widget.cget("state")) != tk.NORMAL:
        return
    try:
        text = widget.clipboard_get()
    except tk.TclError:
        return
    if has_selection(widget):
        widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
    widget.insert(tk.INSERT, text)


def show_formula_browser(latex_formula: str) -> str:
    """Render selected LaTeX with MathJax in the system browser."""

    title = html.escape(latex_formula.strip()[:60] or "Formula")
    html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>
  body {{ font-family: -apple-system, Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
  .container {{ background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
  .formula {{ font-size: 24px; margin: 20px 0; color: #333; white-space: pre-wrap; }}
</style>
</head>
<body>
<div class="container">
<div class="formula">{html.escape(latex_formula)}</div>
</div>
</body>
</html>"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(html_content)
        temp_file = fh.name
    try:
        webbrowser.open("file://" + temp_file.replace(" ", "%20"))
    except Exception:
        pass
    return temp_file


def render_latex_from_selection(widget: tk.Text) -> None:
    text = selected_text(widget)
    if not text.strip():
        messagebox.showinfo("Render LaTeX", "请先选中要渲染的公式文本")
        return
    try:
        show_formula_browser(text)
    except Exception as exc:
        messagebox.showerror("Error", f"Error rendering LaTeX: {exc}")


def show_context_menu(event: tk.Event) -> None:
    widget = event.widget
    root = widget.winfo_toplevel()
    menu = tk.Menu(root, tearoff=0)
    editable = str(widget.cget("state")) == tk.NORMAL
    if editable:
        menu.add_command(label="Cut", command=lambda: cut_selection(widget))
    menu.add_command(label="Copy", command=lambda: copy_selection(widget))
    if editable:
        menu.add_command(label="Paste", command=lambda: paste_clipboard(widget))
        menu.add_command(label="Delete", command=lambda: delete_selection(widget))
    menu.add_separator()
    menu.add_command(
        label="Render LaTeX", command=lambda: render_latex_from_selection(widget)
    )
    try:
        menu.tk_popup(event.x_root, event.y_root)
    finally:
        try:
            menu.grab_release()
        except tk.TclError:
            pass


# ---------------------------------------------------------------------------
# Text widgets with change notifications / line numbers
# ---------------------------------------------------------------------------

class TextLineNumbers(tk.Canvas):
    def __init__(self, *args, **kwargs) -> None:
        tk.Canvas.__init__(self, *args, **kwargs)
        self.textwidget: Optional[tk.Text] = None
        self.font = tkfont.Font(family="Monospace", size=10)
        self._redraw_job = None
        self.bind("<Destroy>", self._on_destroy, add="+")

    def attach(self, text_widget: tk.Text) -> None:
        self.textwidget = text_widget

    def schedule_redraw(self, *args) -> None:
        # Coalesce repeated <<Change>> events into one idle redraw.
        if self._redraw_job is not None:
            return
        try:
            self._redraw_job = self.after_idle(self.redraw)
        except tk.TclError:
            self._redraw_job = None

    def _cancel_redraw(self) -> None:
        if self._redraw_job is not None:
            try:
                self.after_cancel(self._redraw_job)
            except tk.TclError:
                pass
            self._redraw_job = None

    def _on_destroy(self, event) -> None:
        if event.widget is self:
            self._cancel_redraw()
            self.textwidget = None

    def redraw(self, *args) -> None:
        self._redraw_job = None
        try:
            self.delete("all")
            if not self.textwidget:
                return
            i = self.textwidget.index("@0,0")
            max_line = 0
            count = 0
            while count < 10000:
                count += 1
                dline = self.textwidget.dlineinfo(i)
                if not dline:
                    break
                y = dline[1]
                linenum = str(i).split(".")[0]
                text_width = self.font.measure(linenum + " ")
                max_line = max(max_line, text_width)
                self.create_text(
                    max_line + 5,
                    y,
                    anchor="ne",
                    text=linenum,
                    font=self.font,
                    fill="blue",
                )
                i = self.textwidget.index("%s+1line" % i)
            self.config(width=max_line + 10)
        except tk.TclError:
            # Widget is being destroyed.
            return


class CustomText(tk.Text):
    """Text widget that emits ``<<Change>>`` on edits and view changes."""

    def __init__(self, *args, **kwargs) -> None:
        tk.Text.__init__(self, *args, **kwargs)
        self._orig = self._w + "_orig"
        self.tk.call("rename", self._w, self._orig)
        self.tk.createcommand(self._w, self._proxy)

        self.search_query: Optional[str] = None
        self.search_pos = "1.0"
        self.search_active = False
        self.search_wrapped = False

    def _proxy(self, *args):
        cmd = (self._orig,) + args
        result = self.tk.call(cmd)
        if not args:
            return result
        first = args[0]
        changed = (
            first in ("insert", "replace", "delete")
            or args[0:3] == ("mark", "set", "insert")
            or args[0:2] in (
                ("xview", "moveto"),
                ("xview", "scroll"),
                ("yview", "moveto"),
                ("yview", "scroll"),
            )
        )
        if changed:
            try:
                self.event_generate("<<Change>>", when="tail")
            except tk.TclError:
                pass
        return result


# ---------------------------------------------------------------------------
# Search (Ctrl-F / Ctrl-G)
# ---------------------------------------------------------------------------

def search_prompt(widget: tk.Text) -> None:
    parent = widget.winfo_toplevel()
    query = simpledialog.askstring("Search", "Enter text:", parent=parent)
    if not query:
        return
    widget.search_query = query
    widget.search_pos = "1.0"
    widget.search_wrapped = False
    search_next(widget)


def search_next(widget: tk.Text) -> None:
    if widget.search_active or not widget.search_query:
        return
    widget.search_active = True
    try:
        widget.tag_remove("found", "1.0", tk.END)
        widget.tag_remove("current_match", "1.0", tk.END)
        widget.tag_config("found", background="yellow")
        widget.tag_config("current_match", background="orange")

        query = widget.search_query
        start_pos = widget.search_pos or "1.0"
        pos_start = widget.search(query, start_pos, stopindex=tk.END, nocase=True)
        if pos_start:
            widget.search_wrapped = False
        elif not widget.search_wrapped:
            # Wrap around once before reporting that there are no matches.
            widget.search_wrapped = True
            pos_start = widget.search(query, "1.0", stopindex=tk.END, nocase=True)
        if pos_start:
            pos_end = f"{pos_start}+{len(query)}c"
            widget.tag_add("found", pos_start, pos_end)
            widget.tag_add("current_match", pos_start, pos_end)
            widget.see(pos_start)
            widget.mark_set(tk.INSERT, pos_end)
            widget.search_pos = pos_end
        else:
            messagebox.showinfo("Search", "No more matches", parent=widget)
            widget.search_pos = "1.0"
            widget.search_wrapped = False
    except tk.TclError:
        pass
    finally:
        widget.search_active = False


# ---------------------------------------------------------------------------
# Attachment strip
# ---------------------------------------------------------------------------

class AttachmentStrip(tk.Frame):
    """Horizontal preview bar for pending image attachments."""

    def __init__(
        self,
        parent,
        on_remove: Callable[[int], None],
        *args,
        **kwargs,
    ) -> None:
        super().__init__(parent, *args, **kwargs)
        self.on_remove = on_remove
        self._photos: List[object] = []
        self._attachments: Sequence[object] = ()

    def set_attachments(self, attachments: Sequence[object]) -> None:
        self._attachments = list(attachments)
        for child in self.winfo_children():
            child.destroy()
        self._photos = []
        for index, attachment in enumerate(self._attachments):
            card = tk.Frame(self, bd=1, relief=tk.SOLID, padx=4, pady=2)
            card.pack(side=tk.LEFT, padx=4, pady=2, anchor="n")
            thumb_added = False
            if ImageTk is not None:
                try:
                    pil_thumb = attachment.thumbnail((88, 88))
                    if pil_thumb is not None:
                        photo = ImageTk.PhotoImage(pil_thumb)
                        self._photos.append(photo)
                        img_label = tk.Label(card, image=photo)
                        img_label.pack(side=tk.TOP)
                        thumb_added = True
                except Exception:
                    thumb_added = False
            name = attachment.filename or "image"
            if len(name) > 28:
                name = name[:12] + "..." + name[-12:]
            info = attachment.label
            if thumb_added:
                info = name
                if attachment.width and attachment.height:
                    info += f"\n{attachment.width}x{attachment.height}"
            else:
                info = attachment.label
            text_label = tk.Label(card, text=info, justify=tk.LEFT, anchor="w")
            text_label.pack(side=tk.LEFT, padx=(4, 2))
            remove_button = tk.Button(
                card,
                text="x",
                command=lambda i=index: self.on_remove(i),
                padx=4,
                pady=0,
                bd=0,
            )
            remove_button.pack(side=tk.RIGHT, anchor="n")

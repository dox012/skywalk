"""Always-on-top Windows bubble: Skywalk's running indicator and chat panel.

A rounded black card. It shows spoken `say` / done text in a scrollable
history with a right-side scrollbar, an interrupt button, voice on/off and
manual text input in the voice loop, plus drag-to-move, corner resize, a close
button, and click-through while the agent injects input. Geometry is persisted
to a small JSON file.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
from collections.abc import Callable
from pathlib import Path

_MAX_CHARS = 2000
_TRANSPARENT = "#fe01fe"
_CARD = "#0f0f10"
_FG = "#f4f4f5"
_MUTED = "#9ca3af"
_BORDER = "#2f2f33"
_SUBTLE = "#1c1c1f"
_GREEN = "#4ade80"
_BLUE = "#60a5fa"
_AMBER = "#fbbf24"
_GRAY = "#9ca3af"
_RED = "#f87171"
_FONT = "Segoe UI"
_MIN_W, _MIN_H = 600, 200
_DEFAULT_W, _DEFAULT_H = 920, 270
_STATE_VERSION = 4


def _asset_file(name: str) -> Path | None:
    """Locate a bundled asset in development and in the PyInstaller onefile."""
    bases: list[Path] = []
    if getattr(sys, "_MEIPASS", None):
        bases.append(Path(sys._MEIPASS) / "skywalk" / "assets")
    bases.append(Path(__file__).resolve().parent.parent / "assets")
    for base in bases:
        path = base / name
        if path.is_file():
            return path
    return None


def speech_text(text: str) -> str:
    """One clean, bounded line for the bubble."""
    line = " ".join((text or "").split())
    if len(line) > _MAX_CHARS:
        line = line[: _MAX_CHARS - 1] + "…"
    return line


def _round_points(x1: float, y1: float, x2: float, y2: float, r: float) -> list[float]:
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


class Bubble:
    def __init__(
        self,
        *,
        voice_loop: bool = False,
        width: int = _DEFAULT_W,
        height: int = _DEFAULT_H,
        state_path: str | Path | None = None,
    ):
        import tkinter as tk

        self._speech: queue.Queue[tuple[str, str]] = queue.Queue()
        self._lines: list[tuple[str, str]] = []
        self._streaming = False
        self._closed = False
        self._pump: asyncio.Task | None = None
        self._loop = asyncio.get_running_loop()
        self.on_close: Callable[[], None] | None = None
        self.on_interrupt: Callable[[], None] | None = None
        self.on_voice_toggle: Callable[[], None] | None = None
        self.on_submit: Callable[[str], None] | None = None
        self._click_through = False
        self._hwnd: int | None = None
        self._rect = (0, 0, width, height)
        self._keyboard_owned = False
        self._state_path = Path(state_path) if state_path is not None else None
        self._saved = self._read_state()
        self._drag = (0, 0)
        self._resize_origin = (0, 0, width, height)

        root = tk.Tk()
        self.root = root
        root.title("Skywalk")
        self._icon_photo = None
        icon_ico = _asset_file("skywalk.ico")
        icon_64 = _asset_file("skywalk_64.png")
        if sys.platform == "win32" and icon_ico is not None:
            try:
                root.iconbitmap(default=str(icon_ico))
            except Exception:
                pass
        elif icon_64 is not None:
            try:
                self._icon_photo = tk.PhotoImage(file=str(icon_64))
                root.iconphoto(True, self._icon_photo)
            except Exception:
                pass
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=_TRANSPARENT)
        try:
            root.attributes("-transparentcolor", _TRANSPARENT)
        except Exception:
            pass
        root.withdraw()

        self.canvas = tk.Canvas(root, bg=_TRANSPARENT, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        self.frame = tk.Frame(root, bg=_CARD, padx=12, pady=10)
        self.frame.place(x=14, y=12, width=width - 28, height=height - 26)
        self.frame.grid_columnconfigure(0, weight=1)
        self.frame.grid_rowconfigure(0, weight=1)

        # Scrollable spoken history: fixed rows below it never get squeezed.
        self.body_frame = tk.Frame(self.frame, bg=_CARD)
        self.body_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        self.body_frame.grid_rowconfigure(0, weight=1)
        self.body_frame.grid_columnconfigure(0, weight=1)
        self.body_text = tk.Text(
            self.body_frame,
            bg=_CARD,
            fg=_FG,
            font=(_FONT, 10),
            relief="flat",
            bd=0,
            highlightthickness=0,
            wrap="word",
            state="disabled",
            cursor="arrow",
            selectbackground="#2563eb",
            selectforeground="#ffffff",
            padx=0,
            pady=0,
        )
        self.body_text.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = tk.Scrollbar(
            self.body_frame,
            orient="vertical",
            command=self.body_text.yview,
            bg="#52525b",
            troughcolor="#1c1c1f",
            activebackground="#60a5fa",
            highlightthickness=0,
            bd=0,
            width=14,
            elementborderwidth=0,
        )
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.body_text.configure(yscrollcommand=self.scrollbar.set)
        self.body_text.tag_configure("user_label", foreground="#93c5fd", font=(_FONT, 8, "bold"))
        self.body_text.tag_configure("assistant_label", foreground="#9ca3af", font=(_FONT, 8, "bold"))
        self.body_text.tag_configure("user_body", foreground="#dbeafe", lmargin1=8, lmargin2=8, rmargin=8)
        self.body_text.tag_configure("assistant_body", foreground="#f4f4f5", lmargin1=8, lmargin2=8, rmargin=8)
        self.body = self.body_text

        # Bottom row: Skywalk title, status, interrupt, voice, input, send, close.
        self.controls = tk.Frame(self.frame, bg=_CARD)
        self.controls.grid(row=1, column=0, sticky="ew", pady=(2, 2))
        self._logo_image = None
        logo_path = _asset_file("skywalk_32.png")
        if logo_path is not None:
            try:
                self._logo_image = tk.PhotoImage(file=str(logo_path))
            except Exception:
                self._logo_image = None
        self.logo = (
            tk.Label(self.controls, image=self._logo_image, bg=_CARD, bd=0)
            if self._logo_image is not None
            else None
        )
        self.title = tk.Label(
            self.controls, text="Skywalk", bg=_CARD, fg=_FG, font=(_FONT, 11, "bold"), anchor="w"
        )
        self.status = tk.Label(self.controls, text="● 运行中", bg=_CARD, fg=_GREEN, font=(_FONT, 9), anchor="w")
        self.close_btn = tk.Label(
            self.controls, text="×", bg=_CARD, fg=_MUTED, font=(_FONT, 13), cursor="hand2", padx=4
        )
        self.close_btn.bind("<Button-1>", lambda _e: self._close_clicked())
        self.close_btn.bind("<Enter>", lambda _e: self.close_btn.config(bg=_SUBTLE))
        self.close_btn.bind("<Leave>", lambda _e: self.close_btn.config(bg=_CARD))
        self.interrupt_btn = None
        self.voice_btn = None
        self.entry = None
        self.action_btn = None
        self._busy = False
        if voice_loop:
            self.voice_btn = tk.Label(
                self.controls,
                text="语音 开",
                bg=_SUBTLE,
                fg=_GREEN,
                font=(_FONT, 9),
                cursor="hand2",
                padx=10,
                pady=5,
            )
            self.voice_btn.bind("<Button-1>", lambda _e: self._toggle_clicked())
            # One right-hand button: 发送 while idle, square ■ stop while a
            # task or TTS is running.
            self.action_btn = tk.Label(
                self.controls,
                text="发送",
                bg=_FG,
                fg="#111111",
                font=(_FONT, 9),
                cursor="hand2",
                padx=12,
                pady=5,
            )
            self.action_btn.bind("<Button-1>", lambda _e: self._action_clicked())
            self.entry = tk.Entry(
                self.controls,
                bg=_SUBTLE,
                fg=_FG,
                insertbackground=_FG,
                relief="flat",
                highlightthickness=1,
                highlightbackground=_BORDER,
                highlightcolor="#6b7280",
                font=(_FONT, 10),
            )
            self.entry.bind("<Button-1>", lambda _e: self.entry.focus_set())
            self.entry.bind("<Return>", lambda _e: (self._submit_clicked(), "break")[1])
        else:
            self.interrupt_btn = tk.Label(
                self.controls,
                text="■",
                bg="#b91c1c",
                fg="#ffffff",
                font=(_FONT, 10),
                cursor="hand2",
                padx=10,
                pady=5,
            )
            self.interrupt_btn.bind("<Button-1>", lambda _e: self._interrupt_clicked())
        # Pack right-hand side first, then left-hand side, entry fills the middle.
        self.close_btn.pack(side="right", padx=(4, 0))
        if self.action_btn is not None:
            self.action_btn.pack(side="right", padx=(6, 0))
        if self.interrupt_btn is not None:
            self.interrupt_btn.pack(side="right", padx=(6, 0))
        if self.logo is not None:
            self.logo.pack(side="left", padx=(0, 5))
        self.title.pack(side="left", padx=(0, 8))
        self.status.pack(side="left", padx=(0, 10))
        if self.voice_btn is not None:
            self.voice_btn.pack(side="left", padx=(0, 6))
        if self.entry is not None:
            self.entry.pack(side="left", fill="x", expand=True, ipady=3)

        self.grip = tk.Label(
            root, text="◢", bg=_CARD, fg="#6b7280", font=(_FONT, 9), cursor="size_nw_se"
        )
        self.grip.place(relx=1.0, rely=1.0, x=-9, y=-7, anchor="se")
        self.grip.bind("<ButtonPress-1>", self._resize_start)
        self.grip.bind("<B1-Motion>", self._resize_drag)
        self.grip.bind("<ButtonRelease-1>", lambda _e: self._save_state())

        drag_widgets = [self.canvas, self.frame, self.title, self.status]
        if self.logo is not None:
            drag_widgets.append(self.logo)
        for widget in drag_widgets:
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._drag_to)
            widget.bind("<ButtonRelease-1>", lambda _e: self._save_state())

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h, x, y = self._initial_geometry(sw, sh, width, height)
        root.geometry(f"{w}x{h}+{x}+{y}")
        root.bind("<Configure>", self._on_configure)
        root.deiconify()
        root.update()
        self._redraw()
        self._update_ownership()
        self._pump = self._loop.create_task(self._pump_loop())

    def _read_state(self) -> dict:
        if self._state_path is None:
            return {}
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _initial_geometry(self, sw: int, sh: int, width: int, height: int) -> tuple[int, int, int, int]:
        x, y = max(0, (sw - width) // 2), max(24, sh - height - 72)
        w, h = width, height
        vals = [self._saved.get(k) for k in ("x", "y", "w", "h")]
        if (
            self._saved.get("version") == _STATE_VERSION
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        ):
            sx, sy, sw_, sh_ = (int(v) for v in vals)
            if sw_ >= _MIN_W and sh_ >= _MIN_H:
                w, h, x, y = sw_, sh_, sx, sy
        w = min(max(_MIN_W, w), max(_MIN_W, sw - 8))
        h = min(max(_MIN_H, h), max(_MIN_H, sh - 8))
        x = max(0, min(x, max(0, sw - w)))
        y = max(0, min(y, max(0, sh - h)))
        return w, h, x, y

    def _save_state(self) -> None:
        if self._state_path is None or self.root is None:
            return
        try:
            data = {
                "version": _STATE_VERSION,
                "x": int(self.root.winfo_x()),
                "y": int(self.root.winfo_y()),
                "w": int(self.root.winfo_width()),
                "h": int(self.root.winfo_height()),
            }
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_name(self._state_path.name + ".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception:
            pass

    def _on_configure(self, _event=None) -> None:
        self._redraw()

    def _redraw(self) -> None:
        if self.root is None:
            return
        try:
            w, h = self.root.winfo_width(), self.root.winfo_height()
        except Exception:
            return
        if w < 10 or h < 10:
            return
        self.canvas.delete("card")
        self.canvas.create_polygon(
            _round_points(1, 1, w - 1, h - 1, 18),
            smooth=True,
            splinesteps=36,
            fill=_CARD,
            outline=_BORDER,
            width=1,
            tags="card",
        )
        self.frame.place_configure(x=14, y=12, width=max(1, w - 28), height=max(1, h - 26))

    def _start_drag(self, event) -> None:
        self._drag = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _drag_to(self, event) -> None:
        self.root.geometry(f"+{event.x_root - self._drag[0]}+{event.y_root - self._drag[1]}")

    def _resize_start(self, event) -> None:
        self._resize_origin = (
            event.x_root,
            event.y_root,
            self.root.winfo_width(),
            self.root.winfo_height(),
        )

    def _resize_drag(self, event) -> None:
        x0, y0, w0, h0 = self._resize_origin
        w = max(_MIN_W, w0 + event.x_root - x0)
        h = max(_MIN_H, h0 + event.y_root - y0)
        self.root.geometry(f"{w}x{h}+{self.root.winfo_x()}+{self.root.winfo_y()}")

    def _close_clicked(self) -> None:
        self.set_status("停止中…", _AMBER)
        if self.on_close:
            self._loop.call_soon_threadsafe(self.on_close)

    def _interrupt_clicked(self) -> None:
        if self.on_interrupt:
            self._loop.call_soon_threadsafe(self.on_interrupt)

    def _action_clicked(self) -> None:
        if self._busy:
            self._interrupt_clicked()
        else:
            self._submit_clicked()

    def set_busy(self, busy: bool) -> None:
        """Switch the shared button between 发送 and the square interrupt key."""
        self._busy = bool(busy)
        if self.action_btn is None or self.root is None:
            return
        if self._busy:
            self.action_btn.config(text="■", bg="#b91c1c", fg="#ffffff", font=(_FONT, 10), padx=10)
        else:
            self.action_btn.config(text="发送", bg=_FG, fg="#111111", font=(_FONT, 9), padx=12)

    def _toggle_clicked(self) -> None:
        if self.on_voice_toggle:
            self._loop.call_soon_threadsafe(self.on_voice_toggle)

    def _submit_clicked(self) -> None:
        if self.entry is None or self.on_submit is None:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.entry.focus_set()
        self._loop.call_soon_threadsafe(self.on_submit, text)

    def set_status(self, text: str, color: str = _GREEN) -> None:
        if self.root is not None:
            self.status.config(text=f"● {text}", fg=color)

    def set_voice_enabled(self, enabled: bool) -> None:
        if self.voice_btn is not None:
            self.voice_btn.config(text="语音 开" if enabled else "语音 关", fg=_GREEN if enabled else _GRAY)

    def _window_handle(self) -> int:
        import ctypes
        from ctypes import wintypes

        if self._hwnd is None and self.root is not None:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
            user32.GetAncestor.restype = wintypes.HWND
            hwnd = user32.GetAncestor(self.root.winfo_id(), 2)  # GA_ROOT
            self._hwnd = int(hwnd or self.root.winfo_id())
        return int(self._hwnd or 0)

    def _update_ownership(self) -> None:
        """Cache window rect and keyboard ownership for the input monitor."""
        if self.root is None:
            return
        try:
            self._rect = (
                self.root.winfo_rootx(),
                self.root.winfo_rooty(),
                self.root.winfo_width(),
                self.root.winfo_height(),
            )
        except Exception:
            pass
        if sys.platform == "win32":
            try:
                import ctypes

                fg = ctypes.windll.user32.GetForegroundWindow()
                self._keyboard_owned = bool(fg and fg == self._window_handle())
            except Exception:
                self._keyboard_owned = False

    def owns_pointer(self) -> bool:
        """True when the system cursor is over the bubble window."""
        if self._closed or self.root is None or sys.platform != "win32":
            return False
        try:
            import ctypes
            from ctypes import wintypes

            pt = wintypes.POINT()
            if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return False
        except Exception:
            return False
        x, y, w, h = self._rect
        return x <= pt.x < x + w and y <= pt.y < y + h

    def owns_input(self, kind: str) -> bool:
        """Mouse input over the bubble and keyboard input while it has focus
        are UI interaction, not a takeover of the agent's target app."""
        if self._closed or self.root is None:
            return False
        if kind.startswith("mouse") or kind in ("scroll", "mouse_drag"):
            return self.owns_pointer()
        if kind.startswith("key"):
            return self._keyboard_owned
        return False

    def set_click_through(self, active: bool) -> None:
        """Let injected mouse clicks pass through the window while acting."""
        if sys.platform != "win32" or self.root is None or self._click_through == active:
            return
        import ctypes
        from ctypes import wintypes

        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            hwnd = self._window_handle()
            if not hwnd:
                return
            user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            user32.SetWindowLongW.restype = ctypes.c_long
            user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, wintypes.UINT]
            user32.SetWindowPos.restype = wintypes.BOOL
            GWL_EXSTYLE, WS_EX_TRANSPARENT, WS_EX_LAYERED = -20, 0x20, 0x80000
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style = (style | WS_EX_TRANSPARENT | WS_EX_LAYERED) if active else (style & ~WS_EX_TRANSPARENT)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0037)  # NOMOVE|NOSIZE|NOZORDER|NOACTIVATE|FRAMECHANGED
            self._click_through = active
        except Exception:
            pass

    def speech(self, text: str) -> None:
        """Queue assistant spoken text for display (called alongside TTS)."""
        line = speech_text(text)
        if line:
            self._speech.put_nowait(("assistant", line))

    def speech_stream_start(self) -> None:
        """Start one assistant bubble entry that grows while chat streams."""
        self._speech.put_nowait(("stream_start", ""))

    def speech_stream_chunk(self, text: str) -> None:
        if text:
            self._speech.put_nowait(("stream_chunk", text))

    def speech_stream_end(self, text: str) -> None:
        self._speech.put_nowait(("stream_end", text))

    def user(self, text: str) -> None:
        """Queue the user's input (ASR transcript or typed text) for display."""
        line = speech_text(text)
        if line:
            self._speech.put_nowait(("user", line))

    def _apply_speech_event(self, role: str, line: str) -> None:
        if role == "stream_start":
            if not getattr(self, "_streaming", False):
                self._lines.append(("assistant", ""))
                self._streaming = True
            return
        if role == "stream_chunk":
            if not getattr(self, "_streaming", False):
                self._lines.append(("assistant", ""))
                self._streaming = True
            old = self._lines[-1][1] if self._lines else ""
            self._lines[-1] = ("assistant", (old + line)[:_MAX_CHARS])
            return
        if role == "stream_end":
            if getattr(self, "_streaming", False):
                final = speech_text(line)
                if final:
                    self._lines[-1] = ("assistant", final)
                elif self._lines and self._lines[-1] == ("assistant", ""):
                    self._lines.pop()
                self._streaming = False
            return
        self._streaming = False
        self._lines.append((role, line))

    def _drain(self) -> None:
        changed = False
        while True:
            try:
                role, line = self._speech.get_nowait()
            except queue.Empty:
                break
            changed = True
            self._apply_speech_event(role, line)
        if not changed or self.root is None:
            return
        if len(self._lines) > 200:
            self._lines = self._lines[-200:]
        self.body_text.configure(state="normal")
        self.body_text.delete("1.0", "end")
        for i, (role, line) in enumerate(self._lines):
            if i:
                self.body_text.insert("end", "\n\n")
            if role == "user":
                self.body_text.insert("end", "你\n", ("user_label",))
                self.body_text.insert("end", line, ("user_body",))
            else:
                self.body_text.insert("end", "Skywalk\n", ("assistant_label",))
                self.body_text.insert("end", line, ("assistant_body",))
        self.body_text.configure(state="disabled")
        self.body_text.see("end")

    async def _pump_loop(self) -> None:
        try:
            while not self._closed:
                self._drain()
                self.root.update_idletasks()
                self.root.update()
                self._update_ownership()
                await asyncio.sleep(0.05)
        except Exception:
            self._closed = True

    async def aclose(self) -> None:
        if self._closed and self.root is None:
            return
        self._closed = True
        self._save_state()
        task = self._pump
        self._pump = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        root, self.root = self.root, None
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

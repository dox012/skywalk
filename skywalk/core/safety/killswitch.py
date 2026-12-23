"""Kill switch: Esc twice within 1 s stops everything. Pure logic + flag."""

from __future__ import annotations

import threading
from typing import Callable


class KillSwitch:
    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._last_esc: float | None = None
        self._stopped = threading.Event()
        self.reason: str | None = None
        self._lock = threading.Lock()
        self._listeners: list[Callable[[], None]] = []

    def on_trigger(self, callback: Callable[[], None]) -> None:
        """Run `callback` once when the switch triggers (or at once if it
        already did). Called on the triggering thread; keep it thread-safe."""
        with self._lock:
            if not self._stopped.is_set():
                self._listeners.append(callback)
                return
        callback()

    def on_escape(self, t: float) -> bool:
        """Feed an Esc key-down at time t (seconds). True if this triggers the stop."""
        if self._last_esc is not None and 0 <= t - self._last_esc <= self.window_s:
            self.trigger("Esc pressed twice")
            self._last_esc = None
            return True
        self._last_esc = t
        return False

    def trigger(self, reason: str) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            self.reason = reason
            self._stopped.set()
            listeners, self._listeners = self._listeners, []
        for callback in listeners:
            try:
                callback()
            except Exception:
                pass

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

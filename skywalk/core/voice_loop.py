"""State for `skywalk run --voice --loop`: one continuous voice session on the
brain side, with a bounded rolling history of earlier requests and results.

The history file is the complete record for this computer (one JSON list, under
the data folder, owner-only where the OS supports modes). Only the newest
`max_context` entries are sent to the planner on each task, fenced and
labelled untrusted data by history.hint(). Entries follow the server session's
caps when sent: request 300 characters, result 400 characters.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .history import TASK_HISTORY, history_hint

MAX_STORED = 1000  # the file keeps the full recent record; the planner sees max_context
MAX_HINT_REQUEST = 300
MAX_HINT_RESULT = 400


@dataclass
class HistoryEntry:
    request: str
    result: str
    at: float


@dataclass
class LoopUtterance:
    """One accepted utterance waiting for, or running as, a task."""

    text: str
    final: str | None = None
    from_partial: bool = False
    started: bool = False
    brain: Any = None


class VoiceHistory:
    def __init__(self, path: str | Path | None = None, max_context: int = TASK_HISTORY):
        self.path = Path(path) if path is not None else None
        self.max_context = max(0, int(max_context))
        self.entries: list[HistoryEntry] = []
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, list):
            return
        entries = []
        for row in data:
            if not isinstance(row, dict):
                continue
            request, result = row.get("request"), row.get("result")
            if not isinstance(request, str) or not isinstance(result, str):
                continue
            at = row.get("at")
            entries.append(HistoryEntry(request, result, float(at) if type(at) in (int, float) else 0.0))
        self.entries = entries[-MAX_STORED:]

    def hint(self) -> str | None:
        if self.max_context <= 0 or not self.entries:
            return None
        rows = [
            (e.request[:MAX_HINT_REQUEST], e.result[:MAX_HINT_RESULT], True)
            for e in self.entries[-self.max_context :]
        ]
        return history_hint(rows, limit=self.max_context)

    def record(self, request: str, result: str) -> str | None:
        """Append one finished task and save. Returns a save error, if any."""
        self.entries.append(HistoryEntry(request.strip(), result.strip(), time.time()))
        if len(self.entries) > MAX_STORED:
            del self.entries[:-MAX_STORED]
        self.error = self.save()
        return self.error

    def save(self) -> str | None:
        if self.path is None:
            return None
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            payload = [
                {"request": e.request, "result": e.result, "at": e.at}
                for e in self.entries
            ]
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
        except OSError as exc:
            return exc.strerror or type(exc).__name__
        return None

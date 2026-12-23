"""Streaming text-to-speech via DeepSeek's WebSocket TTS endpoint.

`wss://api.deepseek.com/v1/tools/tts` accepts text chunks while the model is
still writing, returns binary PCM frames as soon as they are synthesized, and
ends with a JSON finish event. `DeepSeekTTS.play` forwards PCM frames to a
sounddevice output stream, so playback starts before the whole sentence has
been generated. `Speaker` serializes and offloads speech from the brain loop.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Callable
from urllib.parse import urlencode, urlsplit

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import WebSocketException

from ..config import Config, split_spec

TTS_RATE = 24_000
VOICES = frozenset({"stella", "tide"})


def scale_pcm(data: bytes, volume: float) -> bytes:
    """Scale 16-bit little-endian mono PCM by 0..1."""
    if volume >= 0.999:
        return data
    import array

    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    out = array.array("h", (max(-32768, min(32767, int(s * volume))) for s in samples))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


class TTSError(RuntimeError):
    pass


def text_chunks(text: str, limit: int = 80) -> list[str]:
    """Split text at punctuation/whitespace into WebSocket text events."""
    out: list[str] = []
    rest = text
    while len(rest) > limit:
        cut = max(rest.rfind(mark, 0, limit) for mark in "。！？；.!?;\n ")
        cut = cut + 1 if cut >= 0 else limit
        out.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        out.append(rest)
    return out


_TERMINAL = "。！？；!?;\n"


def _stream_cut(buf: str, limit: int = 80) -> int:
    """Length of the earliest ready piece in a growing model stream (0 = wait).

    A finished sentence goes out at once so synthesis starts on the first
    sentence instead of waiting for the whole answer. Without punctuation,
    wait for `limit` characters and split at the last comma/space."""
    if len(buf) < 4:
        return 0
    for i, ch in enumerate(buf[:limit]):
        if ch in _TERMINAL:
            return i + 1
    if len(buf) < limit:
        return 0
    cut = max(buf.rfind(mark, 0, limit) for mark in "，,、 ")
    return cut + 1 if cut > 0 else limit


class DeepSeekTTS:
    name = "deepseek:tts"

    def __init__(self, api_key: str | None, base_url: str, voice_id: str = "stella"):
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.voice_id = voice_id
        self.last_ms = 0.0

    @property
    def key_missing(self) -> bool:
        return not self._key

    def ws_url(self) -> str:
        parts = urlsplit(self.base_url)
        scheme = "wss" if parts.scheme in ("https", "wss") else "ws"
        query = urlencode({"voice_id": self.voice_id, "format": "pcm"})
        return f"{scheme}://{parts.netloc}{parts.path.rstrip('/')}/v1/tools/tts?{query}"

    async def _send_text(self, ws, text: str | AsyncIterator[str]) -> None:
        if isinstance(text, str):
            for piece in text_chunks(text):
                await ws.send(json.dumps({"event": "text", "text": piece}))
        else:
            buf = ""
            async for piece in text:
                if not piece:
                    continue
                buf += piece
                while (cut := _stream_cut(buf)) > 0:
                    await ws.send(json.dumps({"event": "text", "text": buf[:cut]}))
                    buf = buf[cut:]
            if buf.strip():
                await ws.send(json.dumps({"event": "text", "text": buf}))
        await ws.send(json.dumps({"event": "finish_text"}))

    async def stream_pcm(self, text: str | AsyncIterator[str]) -> AsyncIterator[bytes]:
        """Yield raw 24 kHz PCM16 mono frames as DeepSeek synthesizes them."""
        if self.key_missing:
            raise TTSError("no DeepSeek API key (set DEEPSEEK_API_KEY)")
        if isinstance(text, str) and not text.strip():
            return
        headers = {"Authorization": f"Bearer {self._key}"}
        try:
            async with ws_connect(
                self.ws_url(),
                additional_headers=headers,
                open_timeout=10,
                ping_interval=25,
                ping_timeout=25,
                max_size=None,
            ) as ws:
                sender = asyncio.create_task(self._send_text(ws, text))
                finish: dict | None = None
                try:
                    async for message in ws:
                        if isinstance(message, bytes):
                            if message:
                                yield message
                            continue
                        event = json.loads(message)
                        if event.get("event") == "finish":
                            finish = event
                            break
                    await asyncio.gather(sender, return_exceptions=True)
                finally:
                    if not sender.done():
                        sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
                if finish is None:
                    raise TTSError("TTS connection closed before finish")
                if finish.get("code") != "success":
                    raise TTSError(
                        f"TTS failed ({finish.get('code', 'unknown')}): {str(finish.get('message', ''))[:200]}"
                    )
        except TTSError:
            raise
        except (WebSocketException, OSError, ValueError) as exc:
            raise TTSError(f"TTS connection failed: {type(exc).__name__}: {str(exc)[:160]}") from exc

    async def play(self, text: str | AsyncIterator[str], volume: float = 1.0) -> None:
        """Synthesize and play `text` (a string or a growing model stream)."""
        if volume <= 0.0 or (isinstance(text, str) and not text.strip()):
            return
        try:
            import sounddevice as sd
        except Exception as exc:
            raise TTSError("audio playback unavailable (sounddevice is not installed)") from exc
        import threading

        stream = None
        lock = threading.Lock()
        state = {"closed": False}
        interrupted = False
        try:
            stream = sd.RawOutputStream(samplerate=TTS_RATE, channels=1, dtype="int16")
            stream.start()

            def write(pcm: bytes) -> None:
                # PortAudio is not safe to write/abort/close from two threads
                # at once: a barge-in cancelling a blocking write used to
                # crash the whole process (segfault) when the cleanup ran
                # while the worker thread was still in stream.write.
                with lock:
                    if not state["closed"]:
                        stream.write(pcm)

            def cleanup() -> None:
                with lock:
                    state["closed"] = True
                    try:
                        if interrupted:
                            stream.abort()  # discard buffered audio immediately (barge-in/interrupt)
                        else:
                            stream.stop()  # let the last buffered frames finish
                    except Exception:
                        pass
                    try:
                        stream.close()
                    except Exception:
                        pass

            carry = b""
            async for chunk in self.stream_pcm(text):
                data = carry + chunk
                if len(data) % 2:
                    carry, data = data[-1:], data[:-1]
                else:
                    carry = b""
                if not data:
                    continue
                scaled = scale_pcm(data, volume)
                # Small slices keep the longest in-flight write short, so a
                # cancellation can join it and abort cleanly within ~s.
                step = 1920  # 40 ms of 24 kHz mono PCM16
                for start in range(0, len(scaled), step):
                    await asyncio.to_thread(write, scaled[start : start + step])
        except asyncio.CancelledError:
            interrupted = True
            raise
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"audio playback failed: {type(exc).__name__}: {exc}") from exc
        finally:
            if stream is not None:
                # Wait for an in-flight write in a worker thread, not on the
                # event loop, so the loop keeps running while it drains.
                try:
                    await asyncio.to_thread(cleanup)
                except asyncio.CancelledError:
                    cleanup()
                    raise


def make_tts(spec: str, config: Config, voice_id: str = "stella") -> DeepSeekTTS:
    vendor, _model = split_spec(spec)
    if vendor == "off":
        raise ValueError("TTS is off")
    if vendor != "deepseek":
        raise ValueError(f"unknown TTS {spec!r} (use deepseek:tts or off)")
    if voice_id not in VOICES:
        raise ValueError(f"unknown TTS voice {voice_id!r}; use one of: {', '.join(sorted(VOICES))}")
    return DeepSeekTTS(config.api_key("deepseek"), config.base_url("deepseek"), voice_id=voice_id)


class _SpeechStream:
    __slots__ = ("chunks",)

    def __init__(self, chunks: AsyncIterator[str]):
        self.chunks = chunks


class Speaker:
    """Serial background speech worker. `say` never blocks the brain."""

    def __init__(
        self,
        tts: DeepSeekTTS,
        on_error: Callable[[BaseException], None] | None = None,
        on_idle: Callable[[], None] | None = None,
    ):
        self.tts = tts
        self.on_error = on_error
        self.on_idle = on_idle
        self._queue: asyncio.Queue[str | _SpeechStream | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._closed = False
        self._pending = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self.volume = 1.0

    @property
    def busy(self) -> bool:
        return not self._closed and self._pending > 0

    def _notify_idle(self) -> None:
        if self.on_idle is not None:
            try:
                self.on_idle()
            except Exception:
                pass

    def set_volume(self, level: float) -> None:
        """Playback volume 0..1 (0 skips synthesis playback)."""
        self.volume = max(0.0, min(1.0, float(level)))

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text or self._closed:
            return
        self._enqueue(text)

    def say_stream(self, chunks: AsyncIterator[str]) -> None:
        """Speak model text as it arrives, before the answer is complete."""
        if self._closed:
            return
        self._enqueue(_SpeechStream(chunks))

    def _enqueue(self, item: str | _SpeechStream) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
        self._pending += 1
        self._idle.clear()
        self._queue.put_nowait(item)

    async def _run(self) -> None:
        while not self._closed:
            item = await self._queue.get()
            if item is None or self._closed:
                return
            try:
                if isinstance(item, _SpeechStream):
                    if self.volume > 0.001:
                        await self.tts.play(item.chunks, volume=self.volume)
                    else:
                        async for _ in item.chunks:
                            pass
                elif self.volume > 0.001:
                    await self.tts.play(item, volume=self.volume)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self.on_error:
                    self.on_error(exc)
            finally:
                if self._task is asyncio.current_task():
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0:
                        self._idle.set()
                        self._notify_idle()

    async def drain(self, timeout: float = 20.0) -> None:
        """Wait for queued speech to finish (bounded), e.g. before exit."""
        if self._closed or self._pending == 0:
            return
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except asyncio.TimeoutError:
            pass

    def _cancel_current(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._pending = 0
        self._idle.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def interrupt(self) -> None:
        """Stop current speech and drop queued lines, but stay usable."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        self._pending = 0
        self._idle.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._notify_idle()

    def stop(self) -> None:
        """Stop speaking now and close the worker (Esc x2, shutdown)."""
        self._closed = True
        self._cancel_current()

    async def aclose(self) -> None:
        task = self._task
        self.stop()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

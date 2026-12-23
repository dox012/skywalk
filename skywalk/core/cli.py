"""Command line: run the agent loop."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from contextlib import aclosing
from pathlib import Path

from . import __version__
from .config import Config, ConfigError, load_config, split_spec

# --------------------------------------------------------------------- helpers
def _apply_key_envs(cfg: Config, pairs: list[str] | None) -> None:
    for pair in pairs or []:
        vendor, sep, env = pair.partition("=")
        if not sep or not env:
            raise SystemExit(f"--key-env expects VENDOR=ENV_NAME, got {pair!r}")
        cfg.set_key_env(vendor.strip().lower(), env.strip())


def _config_from_args(args) -> Config:
    overrides = {
        "provider": getattr(args, "provider", None),
        "decider": getattr(args, "decider", None),
        "max_turns": getattr(args, "max_turns", None),
        "fps": getattr(args, "fps", None),
        "display": getattr(args, "display", None),
        "stt": getattr(args, "stt", None),
        "stt_language": getattr(args, "stt_language", None),
        "tts": getattr(args, "tts", None),
        "tts_voice": getattr(args, "tts_voice", None),
        "tts_volume": getattr(args, "tts_volume", None),
        "bubble": False if getattr(args, "no_bubble", False) else None,
        "runs_dir": getattr(args, "runs_dir", None),
    }
    cfg = load_config(getattr(args, "config", None), overrides)
    from .audio.stt import normalize_language

    try:
        cfg.stt_language = normalize_language(cfg.stt_language)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    _apply_key_envs(cfg, getattr(args, "key_env", None))
    return cfg


def _key_vendor(spec: str) -> str | None:
    """The vendor whose key a spec needs (None = no key needed)."""
    vendor, rest = split_spec(spec)
    if vendor in {"local", "heuristic", "none", "off", "ollama", "lmstudio", "vllm", "openai-compatible"}:
        return None
    if vendor == "structured":
        return _key_vendor(rest)
    return vendor


def _vendor_has_key(cfg: Config, spec: str) -> bool:
    key_vendor = _key_vendor(spec)
    return key_vendor is None or cfg.api_key(key_vendor) is not None



KEY_ENV_FOR = {"deepseek": "DEEPSEEK_API_KEY"}


async def _run_async(args, cfg: Config) -> int:
    from .act.backend import make_input_backend
    from .act.executor import Executor
    from .brain import Brain, BrainConfig, Printer, RunResult, is_chat_task, timing_table
    from .capture.backends import make_backend
    from .capture.capturer import Capturer
    from .capture.displays import cursor_position, pick_display
    from .capture.gate import ChangeGate
    from .capture.ring import FrameRing
    from .clock import SessionClock
    from .decide import get_decider
    from .providers import get_provider
    from .providers._http import aclose_all
    from .safety import KillSwitch, SafetyGate
    from .tasks import TaskStore
    from .telemetry import Telemetry

    live = bool(args.live)
    clock = SessionClock()
    out = Printer(clock)
    bubble = None
    voice_ctrl: _VoiceLoopController | None = None
    tele = Telemetry(cfg.runs_dir, clock)
    mode = "LIVE" if live else "dry-run (nothing is injected)"
    out(f"skywalk {__version__} | mode={mode} | session {tele.session_id}")

    provider = get_provider(cfg.provider, cfg)
    for note in cfg.kept_local:
        out(f"note: {note}")
    decider_spec = cfg.decider
    if not _vendor_has_key(cfg, decider_spec):
        out(f"decider {decider_spec}: key missing, using offline 'local' decider")
        decider_spec = "local"
    decider = get_decider(decider_spec, cfg)
    out(f"provider={provider.name} decider={getattr(decider, 'name', decider_spec)}")
    tele.event(
        "session",
        version=__version__,
        live=live,
        provider=provider.name,
        decider=decider_spec,
        config={k: v for k, v in cfg.public_dict().items() if k not in {"key_envs", "base_urls"}},
    )

    try:
        display = pick_display(cfg.display)
        backend = make_backend(args.capture_backend)
    except Exception as exc:
        out(f"capture unavailable: {exc}")
        tele.close()
        return 2
    killswitch = KillSwitch()
    exec_backend = make_input_backend(live)
    executor = Executor(
        exec_backend,
        clock,
        killswitch,
        live=live,
        on_input=lambda active: bubble.set_click_through(active) if bubble is not None else None,
    )
    call_soon = asyncio.get_running_loop().call_soon_threadsafe

    stop_wake: dict[str, object] = {"wake": None}

    def wake_stopped_loop() -> None:
        wake = stop_wake["wake"]
        if wake is not None:
            wake()  # type: ignore[operator]

    # Any stop (Esc twice, capture loss, a failed line) wakes an idle
    # --voice --loop that is waiting for the next utterance.
    killswitch.on_trigger(lambda: call_soon(wake_stopped_loop))

    def capture_lost() -> None:
        # Block new input immediately. Release held input on the planner
        # thread even if the model never sends another token.
        killswitch.trigger("screen capture failed")
        call_soon(executor.release_all)

    ring = FrameRing(cfg.ring_size)
    capturer = Capturer(
        backend,
        display,
        clock,
        ring,
        fps=cfg.fps,
        max_edge=cfg.max_edge,
        jpeg_quality=cfg.jpeg_quality,
        gate=ChangeGate(cfg.change_threshold, cfg.heartbeat_s),
        on_capture_lost=capture_lost,
    )
    out(
        f"capture: {backend.name} display {display.display_id} {display.width_pt:.0f}x{display.height_pt:.0f} px "
        f"@{display.scale:g}x, <= {cfg.max_edge} px, {cfg.fps:g} fps max, change-gated"
    )
    capturer.start()

    gate = SafetyGate(
        decider,
        threshold=cfg.risk_threshold,
        timeout_s=cfg.risk_timeout_s,
        mode=cfg.risk_check,
        fast_path=cfg.risk_fast_path,
    )
    tasks = TaskStore(Path(cfg.data_dir) / "tasks.sqlite", session=tele.session_id)
    speaker = None
    if split_spec(cfg.tts)[0] != "off":
        if not _vendor_has_key(cfg, cfg.tts):
            out(f"tts {cfg.tts}: key missing, speech output is off")
        else:
            from .audio.tts import Speaker, make_tts

            try:
                speaker = Speaker(make_tts(cfg.tts, cfg, cfg.tts_voice), on_error=lambda exc: out(f"tts failed: {exc}"))
                speaker.set_volume(cfg.tts_volume)
                out(f"tts: {cfg.tts} voice={cfg.tts_voice} volume={speaker.volume:g} (streaming)")
            except ValueError as exc:
                out(f"tts {cfg.tts}: {exc}; speech output is off")
    if speaker is not None:
        killswitch.on_trigger(lambda: call_soon(speaker.stop))

    task_holder: dict[str, asyncio.Task | None] = {"task": None}
    interrupt_flag = {"requested": False}
    task_active = {"active": False}

    def sync_bubble_busy() -> None:
        if bubble is None:
            return
        speaking = speaker is not None and speaker.busy
        bubble.set_busy(bool(task_active["active"] or speaking))

    if speaker is not None:
        speaker.on_idle = sync_bubble_busy

    def on_barge_in() -> None:
        out("voice barge-in: stopping TTS")
        if speaker is not None:
            speaker.interrupt()

    async def interrupt_current_task() -> None:
        task = task_holder["task"]
        active = task is not None and not task.done()
        interrupt_flag["requested"] = active
        if speaker is not None:
            speaker.interrupt()
        if voice_ctrl is not None:
            voice_ctrl.last = None
            while not voice_ctrl.queue.empty():
                try:
                    voice_ctrl.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        out("interrupt: stopping current task")
        if bubble is not None:
            bubble.set_status("打断中…", "#fbbf24")
        if active:
            task.cancel()
        else:
            sync_bubble_busy()
            if bubble is not None and not killswitch.stopped:
                enabled = bool(voice_ctrl and voice_ctrl.enabled)
                bubble.set_status("监听中" if enabled else "语音已关", "#60a5fa" if enabled else "#9ca3af")

    # Recent assistant speech, used to recognise the microphone hearing
    # Skywalk's own TTS through the speakers (echo) instead of the user.
    spoken_entries: list[dict[str, str]] = []

    def spoken_text() -> str:
        return "\n".join(entry["text"] for entry in spoken_entries if entry["text"])

    def remember_spoken(text: str) -> None:
        spoken_entries.append({"text": text})
        del spoken_entries[:-4]

    def on_speech(text: str) -> None:
        # The bubble shows exactly what TTS speaks (`say` lines and done summary).
        remember_spoken(text)
        if bubble is not None:
            bubble.speech(text)
        if speaker is not None:
            speaker.say(text)

    stream_tasks: set[asyncio.Task] = set()

    def on_speech_stream(chunks) -> None:
        """Route a growing chat answer to the bubble and TTS at once."""
        stream_entry = {"text": ""}
        spoken_entries.append(stream_entry)
        del spoken_entries[:-4]
        if bubble is None and speaker is None:
            async def drain() -> None:
                try:
                    async for chunk in chunks:
                        stream_entry["text"] += chunk
                except Exception:
                    pass

            stream_tasks.add(task := asyncio.create_task(drain()))
            task.add_done_callback(stream_tasks.discard)
            return
        if bubble is None:
            async def tap():
                async for chunk in chunks:
                    stream_entry["text"] += chunk
                    yield chunk

            speaker.say_stream(tap())
            return
        bubble.speech_stream_start()
        if speaker is None:
            async def show() -> None:
                parts: list[str] = []
                try:
                    async for chunk in chunks:
                        parts.append(chunk)
                        stream_entry["text"] += chunk
                        bubble.speech_stream_chunk(chunk)
                except Exception:
                    pass
                finally:
                    bubble.speech_stream_end("".join(parts))

            stream_tasks.add(task := asyncio.create_task(show()))
            task.add_done_callback(stream_tasks.discard)
            return
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def tts_chunks():
            while True:
                chunk = await tts_queue.get()
                if chunk is None:
                    return
                yield chunk

        async def relay() -> None:
            parts: list[str] = []
            try:
                async for chunk in chunks:
                    parts.append(chunk)
                    stream_entry["text"] += chunk
                    bubble.speech_stream_chunk(chunk)
                    tts_queue.put_nowait(chunk)
            except Exception:
                pass
            finally:
                tts_queue.put_nowait(None)
                bubble.speech_stream_end("".join(parts))

        speaker.say_stream(tts_chunks())
        stream_tasks.add(task := asyncio.create_task(relay()))
        task.add_done_callback(stream_tasks.discard)

    show_events = not args.quiet

    def make_brain() -> Brain:
        return Brain(
            provider=provider,
            decider=decider,
            ring=ring,
            executor=executor,
            gate=gate,
            clock=clock,
            telemetry=tele,
            tasks=tasks,
            killswitch=killswitch,
            printer=out,
            cursor=cursor_position,
            speak=on_speech,
            speak_stream=on_speech_stream,
            config=BrainConfig(
                max_turns=cfg.turns_for("drive" if live else "dry-run"),
                max_seconds=cfg.max_seconds,
                max_tokens=cfg.max_tokens,
                frames_per_turn=cfg.frames_per_turn,
                app_response_timeout_s=cfg.app_response_timeout_s,
                coordinate_space=cfg.coordinate_space,
                language=cfg.stt_language,
                dry_run=not live,
                show_events=show_events,
            ),
        )

    brain_holder: dict[str, Brain | None] = {"brain": None}
    monitor = None
    if not args.no_tap:
        from .act.interrupt import UserInputMonitor

        event_loop = asyncio.get_running_loop()

        def on_user_input(kind, keycode=None, at=None):
            if bubble is not None and bubble.owns_input(kind):
                return  # clicking/typing in the bubble is UI input, not a takeover
            current = brain_holder["brain"]
            if current is not None:
                event_loop.call_soon_threadsafe(
                    current.interrupt, f"user {kind}", keycode, time.monotonic() if at is None else at
                )

        executor.user_event_count = lambda: brain_holder["brain"].takeovers if brain_holder["brain"] else 0

        def kill_announced() -> None:
            out("KILL SWITCH: Esc x2, stopping")

        monitor = UserInputMonitor(
            killswitch,
            on_user_input=on_user_input if live else None,
            on_kill=lambda: event_loop.call_soon_threadsafe(kill_announced),
        ).start()
        if monitor.error:
            out(f"warning: {monitor.error}; Esc x2 and user-input interruption are OFF")
            if live:
                out("refusing --live without the input monitor")
                monitor.stop()
                tasks.close()
                tele.close()
                await aclose_all()
                capturer.stop()
                return 2
        else:
            out(
                "input tap on: Esc twice within 1 s stops everything"
                + ("; your input pauses the agent" if live else "")
            )

    if getattr(cfg, "bubble", True):
        try:
            from .bubble import Bubble
            from ._win32 import ensure_dpi_aware

            ensure_dpi_aware()
            bubble = Bubble(voice_loop=bool(getattr(args, "loop", False)), state_path=Path(cfg.data_dir) / "bubble.json")
        except Exception as exc:
            out(f"bubble unavailable: {exc}")

    if bubble is not None:
        bubble.on_close = lambda: killswitch.trigger("closed from bubble")
        bubble.on_interrupt = lambda: asyncio.get_running_loop().create_task(interrupt_current_task())
    loop_mode = bool(getattr(args, "loop", False))
    task_text = args.text
    voice_task = None
    result = None
    try:
        if loop_mode:
            from .voice_loop import VoiceHistory

            turns = 6 if getattr(args, "history_turns", None) is None else args.history_turns
            hist_path = (
                Path(args.history_file)
                if getattr(args, "history_file", None)
                else Path(cfg.data_dir) / "voice-history.json"
            )
            history = VoiceHistory(hist_path, max_context=turns)
            sent = f"last {turns} task(s) to the planner" if turns else "history not sent to the planner"
            out(f"voice loop: history in {hist_path} ({sent})")
            try:
                voice_ctrl = _VoiceLoopController(
                    args,
                    cfg,
                    decider,
                    out,
                    on_speech_start=on_barge_in,
                    on_user_text=bubble.user if bubble is not None else None,
                    is_speaking=lambda: speaker is not None and speaker.busy,
                    spoken_text=spoken_text,
                )
                voice_ctrl.start()
            except Exception as exc:
                out(f"voice input unavailable: {exc}")
                return 2
            queue = voice_ctrl.queue

            async def toggle_voice() -> None:
                enabled = await voice_ctrl.toggle()
                out(f"voice: {'on' if enabled else 'off'}")
                if bubble is not None:
                    bubble.set_voice_enabled(enabled)
                    bubble.set_status("监听中" if enabled else "语音已关", "#60a5fa" if enabled else "#9ca3af")

            def submit_text(text: str) -> None:
                from .voice_loop import LoopUtterance

                if speaker is not None:
                    speaker.interrupt()  # new request barges in over current TTS
                if bubble is not None:
                    bubble.user(text)
                out(f"text task: {text}")
                voice_ctrl.queue.put_nowait(LoopUtterance(text=text, final=text, from_partial=False))

            if bubble is not None:
                bubble.on_voice_toggle = lambda: asyncio.get_running_loop().create_task(toggle_voice())
                bubble.on_submit = submit_text
                bubble.set_status("监听中", "#60a5fa")

            # Esc twice (or capture loss) wakes an idle loop: queue.get() alone
            # would wait forever for an utterance that never comes.
            stop_wake["wake"] = lambda: queue.put_nowait(None)
            if killswitch.stopped:
                queue.put_nowait(None)
            while not killswitch.stopped:
                item = await queue.get()
                if item is None or killswitch.stopped:
                    break
                task_active["active"] = True
                if bubble is not None:
                    bubble.set_status("执行中…", "#fbbf24")
                sync_bubble_busy()
                task_text = item.final if item.final is not None else item.text
                brain = make_brain()
                brain_holder["brain"] = brain
                if monitor:
                    brain.user_idle = monitor.idle_for
                if item.final is not None:
                    # The final transcript already arrived: keep it as the
                    # utterance in the prompt, without a partial upgrade.
                    brain.transcript.append(item.final)
                else:
                    brain.task_from_partial = item.from_partial
                item.started = True
                item.brain = brain
                hint = history.hint()
                if hint:
                    brain.hints.append(hint)
                    brain.private_hints.append(hint)
                request = tasks.add(task_text, activate=True)
                brain.note_task_id = request.id
                out(f"task: {task_text}")
                run_task = asyncio.create_task(
                    brain.run_chat(task_text) if is_chat_task(task_text) else brain.run(task_text)
                )
                task_holder["task"] = run_task
                try:
                    result = await run_task
                except asyncio.CancelledError:
                    if not interrupt_flag["requested"]:
                        raise
                    interrupt_flag["requested"] = False
                    result = RunResult("stopped", summary="interrupted by user", error="interrupted by button")
                finally:
                    task_holder["task"] = None
                    task_active["active"] = False
                # The planner can activate another task or finish this one explicitly.
                if result.status == "done" and (record := tasks.get(request.id)) and record.status != "done":
                    tasks.done(request.id)
                final_task = item.final if item.final is not None else task_text
                if (err := history.record(final_task, _result_text(result))) is not None:
                    out(f"voice history not saved: {err}")
                _report_result(out, result, timing_table)
                sync_bubble_busy()
                if bubble is not None and not killswitch.stopped:
                    bubble.set_status(
                        "监听中" if voice_ctrl.enabled else "语音已关",
                        "#60a5fa" if voice_ctrl.enabled else "#9ca3af",
                    )
            if killswitch.stopped:
                out("voice loop stopped")
            else:
                out("voice input ended; leaving the voice loop")
        else:
            brain = make_brain()
            brain_holder["brain"] = brain
            if monitor:
                brain.user_idle = monitor.idle_for
            if args.voice or args.voice_file:
                from .audio.voice import TranscriptionFailed, VoiceDecisionFailed

                try:
                    task_text = await _voice_start(args, cfg, decider, brain, out)
                except TranscriptionFailed as exc:
                    out(
                        f"speech-to-text failed: {exc}; check the speech-to-text service, its key and the "
                        "network. Nothing to do"
                    )
                    return 3
                except VoiceDecisionFailed:
                    out(
                        "voice decision failed. Speech was transcribed, but the model could not tell "
                        "whether you were addressing Skywalk. Check --decider and try again."
                    )
                    return 3
                except Exception as exc:
                    out(f"voice input unavailable: {exc}")
                    return 2
                if task_text is None:
                    out("no utterance addressed to the agent; nothing to do")
                    return 1
                voice_task = brain._voice_task  # type: ignore[attr-defined]
            if not task_text:
                out("nothing to do: pass --text or --voice/--voice-file")
                return 2
            if bubble is not None:
                bubble.user(task_text)
            # The database outlives this process. A new request owns its notes,
            # even if a previous command left an unfinished task active.
            request = tasks.add(task_text, activate=True)
            brain.note_task_id = request.id
            out(f"task: {task_text}")
            run_task = asyncio.create_task(
                brain.run_chat(task_text) if is_chat_task(task_text) else brain.run(task_text)
            )
            task_holder["task"] = run_task
            try:
                result = await run_task
            except asyncio.CancelledError:
                if not interrupt_flag["requested"]:
                    raise
                interrupt_flag["requested"] = False
                result = RunResult("stopped", summary="interrupted by user", error="interrupted by button")
            finally:
                task_holder["task"] = None
    except KeyboardInterrupt:
        killswitch.trigger("Ctrl+C")
        raise
    else:
        # The planner can activate another task or finish this one explicitly.
        if (
            not loop_mode
            and result is not None
            and result.status == "done"
            and (record := tasks.get(request.id))
            and record.status != "done"
        ):
            tasks.done(request.id)
    finally:
        executor.release_all()
        capturer.stop()
        if monitor:
            monitor.stop()
        if voice_task:
            voice_task.cancel()
        if voice_ctrl is not None:
            await voice_ctrl.close()
        if speaker is not None:
            if not killswitch.stopped:
                await speaker.drain()
            await speaker.aclose()
        if stream_tasks:
            _, pending = await asyncio.wait(list(stream_tasks), timeout=1.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        if bubble is not None:
            await bubble.aclose()
        await aclose_all()

    if loop_mode:
        print(_capture_summary(capturer))
        print(f"log: {tele.path}")
        tele.close()
        tasks.close()
        return 0
    if result is not None:
        _report_result(out, result, timing_table)
    print(_capture_summary(capturer))
    print(f"log: {tele.path}")
    tele.close()
    tasks.close()
    ok = {"done", "asked", "max_turns"} | ({"unverified"} if not live else set())  # dry-run cannot verify
    return 0 if result is not None and result.status in ok else 1


def _voice_stt(cfg: Config):
    """The configured speech-to-text, refused before recording when it cannot run."""
    from .audio import make_stt
    from .audio.stt import missing_key

    if split_spec(cfg.stt)[0] == "off":
        raise SystemExit("speech-to-text is off; pass --stt deepseek:asr to use voice")
    try:
        stt = make_stt(cfg.stt, cfg)
    except ValueError as exc:  # unknown spec, or a local STT URL that is not loopback
        raise SystemExit(f"speech-to-text: {exc}") from None
    if missing_key(stt):
        # Listening without a key turns every utterance into a failure that a
        # live microphone never reports: refuse before recording anything.
        vendor = split_spec(stt.name)[0]
        raise SystemExit(
            f"No key for speech to text {stt.name}, so nothing was recorded. Set "
            f"{KEY_ENV_FOR.get(vendor, 'an API key for ' + vendor)}, pick another --stt."
        )
    return stt


async def _voice_chunks(pipe, source, out):
    """Yield audio chunks, reporting each kind of final failure once."""
    warned_stt = warned_decision = False
    async for chunk in source:
        yield chunk
        if not warned_stt and pipe.stt_failures:
            out(f"speech-to-text failed ({pipe.stt_failures[-1]}). Check --stt. Still listening.")
            warned_stt = True
        if not warned_decision and pipe.had_final_decision_failure:
            out("voice decision failed. Check --decider. Still listening.")
            warned_decision = True


async def _voice_start(args, cfg: Config, decider, brain, out):
    """Start the voice pipeline; return the first utterance addressed to us
    (possibly a partial, before the user finished speaking)."""
    from .audio import VoicePipeline, mic_chunks, wav_chunks
    from .audio.voice import TranscriptionFailed, VoiceDecisionFailed

    stt = _voice_stt(cfg)
    first: asyncio.Future = asyncio.get_running_loop().create_future()

    def on_intent(text: str) -> None:
        out(f"voice intent: {text!r}")
        brain.task_from_partial = True
        if not first.done():
            first.set_result(text)

    def on_final(text: str) -> None:
        out(f"voice final: {text!r}")
        brain.add_utterance(text)

    pipe = VoicePipeline(
        stt,
        decider,
        partial_every_s=cfg.partial_every_s,
        on_intent=on_intent,
        on_final=on_final,
    )
    source = wav_chunks(args.voice_file, realtime=True) if args.voice_file else mic_chunks()
    out(f"voice: {'file ' + args.voice_file if args.voice_file else 'microphone'} -> VAD -> {stt.name}")

    async def run_pipe() -> None:
        try:
            async with aclosing(source):
                await pipe.run(_voice_chunks(pipe, source, out))
        except asyncio.CancelledError:
            first.cancel()
            raise
        except Exception as exc:
            if not first.done():
                first.set_exception(exc)
            elif not first.cancelled():
                out(f"voice input stopped: {exc}")
        else:
            if not first.done():
                if pipe.stt_failures:
                    # Speech was heard and could not be transcribed: not the
                    # same as silence (public issue #166).
                    n, reasons = len(pipe.stt_failures), ", ".join(dict.fromkeys(pipe.stt_failures))
                    first.set_exception(
                        TranscriptionFailed(
                            f"{stt.name} could not transcribe {n} utterance{'s' if n > 1 else ''} ({reasons})"
                        )
                    )
                elif pipe.had_final_decision_failure:
                    first.set_exception(VoiceDecisionFailed())
                else:
                    first.set_result(None)

    worker = asyncio.create_task(run_pipe())
    brain._voice_task = worker  # type: ignore[attr-defined]
    try:
        return await first
    except asyncio.CancelledError:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        raise


class _VoiceLoopController:
    """Restartable continuous microphone pipeline for `run --voice --loop`."""

    def __init__(
        self, args, cfg: Config, decider, out, on_speech_start=None, on_user_text=None, is_speaking=None, spoken_text=None
    ):
        from .voice_loop import LoopUtterance

        self._LoopUtterance = LoopUtterance
        self.cfg = cfg
        self.decider = decider
        self.out = out
        self.on_speech_start = on_speech_start
        self.on_user_text = on_user_text
        self.is_speaking = is_speaking
        self.spoken_text = spoken_text
        self.stt = _voice_stt(cfg)
        self.queue: asyncio.Queue = asyncio.Queue()
        self.last = None
        self.worker: asyncio.Task | None = None
        self.enabled = False
        self._closing = False

    def _on_intent(self, text: str) -> None:
        self.out(f"voice intent: {text!r}")
        utt = self._LoopUtterance(text=text, from_partial=True)
        self.last = utt
        self.queue.put_nowait(utt)

    def _on_final(self, text: str) -> None:
        self.out(f"voice final: {text!r}")
        if self.on_user_text is not None:
            self.on_user_text(text)
        utt = self.last
        self.last = None
        if utt is None:
            self.queue.put_nowait(self._LoopUtterance(text=text, final=text, from_partial=False))
            return
        utt.final = text
        if utt.started and utt.brain is not None:
            utt.brain.add_utterance(text)
        else:
            utt.text = text
            utt.from_partial = False

    async def _run_worker(self) -> None:
        from .audio import VoicePipeline, mic_chunks

        def on_backchannel(text: str) -> None:
            self.out(f"voice backchannel (not interrupting): {text!r}")

        def on_echo(text: str) -> None:
            self.out(f"voice echo ignored: {text!r}")

        pipe = VoicePipeline(
            self.stt,
            self.decider,
            partial_every_s=self.cfg.partial_every_s,
            on_intent=self._on_intent,
            on_final=self._on_final,
            on_backchannel=on_backchannel,
            on_echo=on_echo,
            on_speech_start=self.on_speech_start,
            is_speaking=self.is_speaking,
            spoken_text=self.spoken_text,
        )
        try:
            await pipe.run(_voice_chunks(pipe, mic_chunks(), self.out))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.out(f"voice input stopped: {exc}")
        finally:
            if not self._closing and self.enabled:
                self.queue.put_nowait(None)

    def start(self) -> None:
        if self._closing or self.enabled:
            return
        self.enabled = True
        self.out(f"voice: microphone -> VAD -> {self.stt.name} (loop)")
        self.worker = asyncio.create_task(self._run_worker())

    async def pause(self) -> None:
        self.enabled = False
        worker, self.worker = self.worker, None
        if worker is not None and not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def toggle(self) -> bool:
        if self.enabled:
            await self.pause()
            return False
        self.start()
        return True

    async def close(self) -> None:
        self._closing = True
        await self.pause()


def _result_text(result) -> str:
    """One line for the voice loop history: status, summary and error."""
    if result.status == "unverified":
        text = f"unverified: {result.summary}"
        if result.error:
            text += f" ({result.error})"
    else:
        text = result.status + (f": {result.summary}" if result.summary else "")
        if result.error:
            text += f" [{result.error}]"
    return " ".join(text.split())


def _report_result(out, result, timing_table) -> None:
    """Print one task's result line and timing table (single run or each loop task)."""
    if result.status == "unverified":
        out(
            f"result: unverified after {result.turns} turn(s), {result.commands} command(s); "
            f"model claimed: {result.summary}"
        )
        out(f"  why: {result.error}")
    else:
        out(
            f"result: {result.status} after {result.turns} turn(s), {result.commands} command(s)"
            + (f": {result.summary}" if result.summary else "")
            + (f" [{result.error}]" if result.error else "")
        )
    print(
        "\nPer-action clocks (ms): obs=observation net=transport inf=inference line=writing the line "
        "disp=dispatch app=app response fb=feedback"
    )
    print(timing_table(result.timings))


def _capture_summary(capturer) -> str:
    cs = capturer.stats
    return (
        f"\ncapture: {cs['grabs']} grabs, {cs['kept']} kept by change gate, last grab {cs['grab_ms']} ms, "
        f"encode {cs['encode_ms']} ms" + (f", errors {cs['errors']} ({capturer.last_error})" if cs["errors"] else "")
    )


def cmd_run(args) -> int:
    cfg = _config_from_args(args)
    # A blank path is falsy below and would quietly fall back to the mic or --text.
    if args.voice_file is not None and not args.voice_file.strip():
        print("error: --voice-file requires a nonblank WAV path", file=sys.stderr)
        return 2
    if args.loop:
        if not args.voice or args.voice_file:
            print("error: --loop needs --voice (a microphone); it does not work with --voice-file", file=sys.stderr)
            return 2
        turns = 6 if args.history_turns is None else args.history_turns
        if not 0 <= turns <= 100:
            print("error: --history-turns must be between 0 and 100", file=sys.stderr)
            return 2
        if args.history_file is not None and not args.history_file.strip():
            print("error: --history-file requires a nonblank path", file=sys.stderr)
            return 2
    if args.live:
        if args.no_tap:
            print("Windows live input requires the Esc and user-input hooks. Remove --no-tap.")
            return 2
    # Before the live confirmation and before capture starts.
    if not (args.voice or args.voice_file or (args.text or "").strip()):
        print("nothing to do: pass --text or --voice/--voice-file")
        return 2
    if args.live:
        cfg.dry_run = False
        if not args.yes_live:
            print("LIVE mode moves your mouse and types on this computer. Esc twice stops it.")
            from .safety.terminal import ask_line

            try:
                answer = ask_line("Type 'live' to continue: ")
            except EOFError:
                print("aborted: no terminal to type the confirmation in; use --yes-live to skip it")
                return 2
            except Exception as exc:  # the flush failed: never read keys typed earlier
                print(f"aborted: could not clear the keys typed before the prompt ({exc})")
                return 2
            if answer.strip() != "live":
                print("aborted")
                return 2
    from .safety.acting import AgentActing

    try:
        return asyncio.run(_run_async(args, cfg))
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C); held keys released")
        return 130
    except AgentActing as exc:
        print(f"refusing --live: {exc}", file=sys.stderr)
        return 2




# ------------------------------------------------------------------------ main
STT_LANGUAGE_HELP = (
    "spoken language as an ISO 639-1 code (es, fr, de, pt-BR, ar, hi, zh, ja, ko, ru ...) "
    "or auto (default): sent to speech-to-text and named in the planner prompt"
)


class _ExactArgs(argparse.ArgumentParser):
    """No flag abbreviations: `--yes` is not `--yes-live` and `--no-c` is not
    `--no-confirm` (public #63: a shortened flag could turn a run's checks off
    past a rule that looks for the full name). Subcommands inherit it, since
    argparse builds them from the parent's class."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    p = _ExactArgs(
        prog="skywalk",
        description="Voice-and-screen computer-use agent for Windows",
    )
    p.add_argument("--version", action="version", version=f"skywalk {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the agent loop")
    r.add_argument("--config", help="TOML config path")
    r.add_argument(
        "--key-env",
        action="append",
        metavar="VENDOR=ENV",
        help="read VENDOR's key from env var ENV (e.g. deepseek=MY_DEEPSEEK_KEY)",
    )
    r.add_argument("--display", type=int, help="0 = display under cursor (default), N = Nth display")
    r.add_argument("--capture-backend", default="auto", choices=["auto", "mss"], help=argparse.SUPPRESS)
    r.add_argument("--provider", help="vendor:model")
    r.add_argument(
        "--decider",
        help="local | structured:<provider> | heuristic | none",
    )
    r.add_argument("--text", help="task text")
    r.add_argument("--voice", action="store_true", help="listen on the microphone")
    r.add_argument(
        "--loop",
        action="store_true",
        help="with --voice: after each task, keep listening for the next one (Esc twice or Ctrl+C ends it)",
    )
    r.add_argument(
        "--history-turns",
        type=int,
        metavar="N",
        help="earlier --loop tasks the planner sees (0 = none; default 6)",
    )
    r.add_argument(
        "--history-file",
        metavar="PATH",
        help="file that keeps the --loop task history (default: <data_dir>/voice-history.json)",
    )
    r.add_argument("--voice-file", help="use a 16-bit WAV file as the microphone")
    r.add_argument("--stt", help="speech-to-text spec, e.g. deepseek:asr")
    r.add_argument("--stt-language", metavar="CODE", help=STT_LANGUAGE_HELP)
    r.add_argument("--tts", choices=["deepseek:tts", "off"], help="speech output: deepseek:tts (default) or off")
    r.add_argument("--tts-voice", choices=["stella", "tide"], help="DeepSeek TTS voice (default stella)")
    r.add_argument("--tts-volume", type=float, metavar="0-1", help="TTS playback volume (default 0.5)")
    r.add_argument("--no-bubble", action="store_true", help="hide the floating debug bubble")
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="print commands, inject nothing (default)")
    mode.add_argument("--live", action="store_true", help="inject real input")
    r.add_argument("--yes-live", action="store_true", help="skip the interactive live-mode confirmation")
    r.add_argument("--max-turns", type=int, help="turn limit (default: 6)")
    r.add_argument("--fps", type=float)
    r.add_argument("--runs-dir")
    r.add_argument("--no-tap", action="store_true", help="disable the input monitor (dry-run only on Windows)")
    r.add_argument(
        "--no-confirm", action="store_true", help="accepted for compatibility; confirmations are off"
    )
    r.add_argument("--quiet", action="store_true", help="hide mapped OS events")
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

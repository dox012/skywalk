import asyncio
import json

import pytest

from skywalk import cli as sw_cli
from skywalk.core.audio import tts as tts_mod
from skywalk.core.audio.tts import DeepSeekTTS, Speaker, TTSError, make_tts
from skywalk.core.config import Config


def test_skywalk_config_template_includes_tts(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path / "home"))
    path = sw_cli.ensure_config()
    text = path.read_text(encoding="utf-8")
    assert 'tts = "deepseek:tts"' in text
    assert 'tts_voice = "stella"' in text


def test_skywalk_cli_forwards_tts_options(tmp_path):
    args = sw_cli.build_parser().parse_args(["--tts", "off", "--tts-voice", "tide", "--dry-run"])
    argv = sw_cli.build_argv(args, tmp_path / "c.toml")
    assert ["--tts", "off"] == argv[argv.index("--tts") : argv.index("--tts") + 2]
    assert ["--tts-voice", "tide"] == argv[argv.index("--tts-voice") : argv.index("--tts-voice") + 2]


def test_make_tts_validates_vendor_and_voice():
    cfg = Config()
    assert make_tts("deepseek:tts", cfg).voice_id == "stella"
    with pytest.raises(ValueError):
        make_tts("off", cfg)
    with pytest.raises(ValueError):
        make_tts("other:tts", cfg)
    with pytest.raises(ValueError):
        make_tts("deepseek:tts", cfg, "bad-voice")


class _FakeWS:
    def __init__(self, messages=None, finish=None):
        self.messages = list(messages or [])
        self.finish = finish if finish is not None else {"event": "finish", "code": "success", "message": "ok"}
        self.sent = []
        self.url = None
        self.headers = None

    async def send(self, text):
        self.sent.append(json.loads(text))

    def __aiter__(self):
        async def gen():
            for m in self.messages:
                yield m
            yield json.dumps(self.finish)

        return gen()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _patch_ws(monkeypatch, ws):
    def connect(url, **kwargs):
        ws.url = url
        ws.headers = kwargs.get("additional_headers")
        return ws

    monkeypatch.setattr(tts_mod, "ws_connect", connect)


def test_stream_pcm_uses_websocket_and_streams_text_and_audio(monkeypatch):
    ws = _FakeWS([b"ab", b"cd"])
    _patch_ws(monkeypatch, ws)
    tts = DeepSeekTTS("sk-test", "https://api.deepseek.com", "tide")

    async def collect():
        return b"".join([c async for c in tts.stream_pcm("你好，这是长一点的测试文本。" * 8)])

    audio = asyncio.run(collect())
    assert audio == b"abcd"
    assert ws.url == "wss://api.deepseek.com/v1/tools/tts?voice_id=tide&format=pcm"
    assert ws.headers == {"Authorization": "Bearer sk-test"}
    assert ws.sent[0] == {"event": "text", "text": ws.sent[0]["text"]}
    assert all(m["event"] == "text" and m["text"] for m in ws.sent[:-1])
    assert ws.sent[-1] == {"event": "finish_text"}
    assert "".join(m["text"] for m in ws.sent[:-1]) == "你好，这是长一点的测试文本。" * 8


def test_stream_pcm_accepts_growing_text_stream_and_flushes_sentences(monkeypatch):
    ws = _FakeWS([b"pcm"])
    _patch_ws(monkeypatch, ws)
    tts = DeepSeekTTS("sk-test", "https://api.deepseek.com")

    async def tokens():
        for piece in ["从前", "有个", "老人。", "他修", "钟。", "尾巴"]:
            yield piece

    async def collect():
        return b"".join([c async for c in tts.stream_pcm(tokens())])

    assert asyncio.run(collect()) == b"pcm"
    texts = [m["text"] for m in ws.sent if m["event"] == "text"]
    assert texts == ["从前有个老人。", "他修钟。", "尾巴"]
    assert ws.sent[-1] == {"event": "finish_text"}


def test_tts_cancel_waits_for_inflight_write_before_abort(monkeypatch):
    import sys
    import threading
    from types import SimpleNamespace

    entered = threading.Event()
    release = threading.Event()
    events = []
    busy = {"now": False}

    class FakeStream:
        def __init__(self, **kwargs):
            pass

        def start(self):
            events.append("start")

        def write(self, pcm):
            assert not busy["now"], "concurrent stream access"
            busy["now"] = True
            entered.set()
            release.wait(1.0)
            busy["now"] = False
            events.append("write")

        def abort(self):
            assert not busy["now"], "abort during write"
            events.append("abort")

        def stop(self):
            events.append("stop")

        def close(self):
            events.append("close")

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawOutputStream=FakeStream))
    tts = DeepSeekTTS("sk-test", "https://api.deepseek.com")

    async def pcm(text):
        yield b"\x01\x00" * 4000

    monkeypatch.setattr(tts, "stream_pcm", pcm)

    async def run():
        task = asyncio.create_task(tts.play("hello"))
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set()
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()  # cleanup is waiting for the in-flight write
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert events[-2:] == ["abort", "close"]
    assert events.count("write") == 1


def test_stream_pcm_reports_finish_errors(monkeypatch):
    ws = _FakeWS([], {"event": "finish", "code": "content_filter", "message": "blocked"})
    _patch_ws(monkeypatch, ws)
    tts = DeepSeekTTS("sk-test", "https://api.deepseek.com")

    async def collect():
        return [c async for c in tts.stream_pcm("bad")]

    with pytest.raises(TTSError, match="content_filter"):
        asyncio.run(collect())


def test_stream_pcm_requires_key():
    tts = DeepSeekTTS(None, "https://api.deepseek.com")

    async def collect():
        return [c async for c in tts.stream_pcm("x")]

    with pytest.raises(TTSError, match="API key"):
        asyncio.run(collect())


class _FakeTTS:
    def __init__(self):
        self.seen = []
        self.fail_on = None

    async def play(self, text, volume=1.0):
        self.seen.append(text)
        if text == self.fail_on:
            raise TTSError("boom")
        await asyncio.sleep(0.01)


def test_speaker_queues_and_reports_errors():
    fake = _FakeTTS()
    fake.fail_on = "bad"
    errors = []
    speaker = Speaker(fake, on_error=errors.append)

    async def run():
        speaker.say("one")
        speaker.say("bad")
        speaker.say("two")
        for _ in range(100):
            if fake.seen == ["one", "bad", "two"]:
                break
            await asyncio.sleep(0.01)
        await speaker.aclose()

    asyncio.run(run())
    assert fake.seen == ["one", "bad", "two"]
    assert len(errors) == 1 and "boom" in str(errors[0])


def test_speaker_stop_drops_queue():
    fake = _FakeTTS()
    speaker = Speaker(fake)

    async def run():
        speaker.say("first")
        speaker.say("second")
        speaker.stop()
        assert speaker._closed is True
        await speaker.aclose()

    asyncio.run(run())


def test_start_phrase_matches_task_language():
    from skywalk.core.brain.loop import start_phrase

    assert start_phrase("打开计算器按八") == "好的，我来处理。"
    assert start_phrase("open calculator and press eight") == "Okay, starting."


def test_scale_pcm_halves_amplitude():
    from array import array

    from skywalk.core.audio.tts import scale_pcm

    src = array("h", [1000, -1000, 30000, -30000]).tobytes()
    out = array("h")
    out.frombytes(scale_pcm(src, 0.5))
    assert list(out) == [500, -500, 15000, -15000]


def test_speaker_notifies_when_idle_and_busy_tracks_pending():
    class SlowTTS:
        async def play(self, text, volume=1.0):
            await asyncio.sleep(0.02)

    idle = []
    speaker = Speaker(SlowTTS(), on_idle=lambda: idle.append(speaker.busy))

    async def run():
        speaker.say("hello")
        assert speaker.busy is True
        await speaker.drain(1.0)
        await speaker.aclose()

    asyncio.run(run())
    assert idle and idle[0] is False
    assert speaker.busy is False


def test_speaker_interrupt_stops_current_but_stays_usable():
    class SlowTTS:
        def __init__(self):
            self.seen = []

        async def play(self, text, volume=1.0):
            self.seen.append(text)
            if text == "slow":
                await asyncio.sleep(5)
            await asyncio.sleep(0.01)

    fake = SlowTTS()
    speaker = Speaker(fake)

    async def run():
        speaker.say("slow")
        await asyncio.sleep(0.05)
        speaker.interrupt()
        assert speaker._closed is False
        speaker.say("fast")
        for _ in range(100):
            if "fast" in fake.seen:
                break
            await asyncio.sleep(0.01)
        await speaker.drain(1.0)
        await speaker.aclose()

    asyncio.run(run())
    assert fake.seen == ["slow", "fast"]


def test_chat_task_detection():
    from skywalk.core.brain.loop import is_chat_task

    assert is_chat_task("嗯，给我讲一个故事。")
    assert is_chat_task("你叫什么名字？")
    assert is_chat_task("今天天气怎么样？")
    assert is_chat_task("翻译 I love you")
    assert not is_chat_task("打开计算器按八")
    assert not is_chat_task("把鼠标移动到屏幕中央")
    assert not is_chat_task("现在屏幕上是什么？")
    assert not is_chat_task("点开hello.TXT文件")


def test_voice_pipeline_notifies_on_speech_start():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            return "hello"

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            return [Answer(q.name, q.kind, probability=0.1) for q in questions]

    calls = []
    pipe = VoicePipeline(FakeSTT(), FakeDecider(), on_speech_start=lambda: calls.append(1))

    async def chunks():
        loud = (int(12000)).to_bytes(2, "little", signed=True) * 480  # 30 ms at 16 kHz
        for _ in range(6):
            yield loud, 16000
        silence = b"\x00\x00" * 480
        for _ in range(20):
            yield silence, 16000

    asyncio.run(pipe.run(chunks()))
    assert calls


def _voice_chunks_text(text, *, speaking=True, loud_chunks=6, silence_chunks=20):
    loud = (int(12000)).to_bytes(2, "little", signed=True) * 480  # 30 ms at 16 kHz
    silence = b"\x00\x00" * 480

    async def chunks():
        for _ in range(loud_chunks):
            yield loud, 16000
        for _ in range(silence_chunks):
            yield silence, 16000

    return chunks()


def test_voice_pipeline_backchannel_does_not_barge_in_or_start_task():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            return "嗯"

    seen_states = []

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            seen_states.append(state)
            probs = {"addressed_to_agent": 0.2, "backchannel": 0.95, "intent_complete": 0.1}
            return [Answer(q.name, q.kind, probability=probs[q.name]) for q in questions]

    barges, intents, finals, backs = [], [], [], []
    pipe = VoicePipeline(
        FakeSTT(),
        FakeDecider(),
        on_intent=intents.append,
        on_final=finals.append,
        on_backchannel=backs.append,
        on_speech_start=lambda: barges.append(1),
        is_speaking=lambda: speaking[0],
    )
    speaking = [True]
    events = asyncio.run(pipe.run(_voice_chunks_text("嗯")))
    assert [e.kind for e in events if e.kind == "backchannel"] == ["backchannel"]
    assert backs == ["嗯"]
    assert not barges and not intents and not finals
    assert seen_states and seen_states[0] == {"assistant_speaking": True}


def test_voice_pipeline_ignores_tts_echo_and_keeps_playing():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            return "我叫Skywalk，很高兴和你聊天。有什么我？"

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            raise AssertionError("echo should be filtered before the decider")

    barges, intents, finals, echoes = [], [], [], []
    pipe = VoicePipeline(
        FakeSTT(),
        FakeDecider(),
        on_intent=intents.append,
        on_final=finals.append,
        on_echo=echoes.append,
        on_speech_start=lambda: barges.append(1),
        is_speaking=lambda: True,
        spoken_text=lambda: "我叫 Skywalk，很高兴和你聊天！有什么我可以帮你的吗？",
    )
    events = asyncio.run(pipe.run(_voice_chunks_text("x")))
    assert [e.kind for e in events if e.kind == "echo"] == ["echo"]
    assert echoes == ["我叫Skywalk，很高兴和你聊天。有什么我？"]
    assert not barges and not intents and not finals


def test_voice_pipeline_ignores_echo_from_long_story_sentence():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            # ASR mishears one name and drops a character; still clearly echo.
            return "从前有个叫阿和的年轻人住在山脚下的小村子"

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            raise AssertionError("story echo should not reach the decider")

    story = (
        "从前，有个叫阿禾的年轻人住在山脚下的小村子里。村里人种地靠天吃饭，一到旱季就发愁。"
        "阿禾的爷爷临终前留给他一只旧陶罐，说：这罐子不值钱，可它记得雨的味道。"
    )
    barges, echoes = [], []
    pipe = VoicePipeline(
        FakeSTT(),
        FakeDecider(),
        on_echo=echoes.append,
        on_speech_start=lambda: barges.append(1),
        is_speaking=lambda: True,
        spoken_text=lambda: story,
    )
    events = asyncio.run(pipe.run(_voice_chunks_text("x")))
    assert [e.kind for e in events if e.kind == "echo"] == ["echo"]
    assert not barges
    assert echoes


def test_voice_pipeline_long_real_speech_barges_in_after_decision():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            return "打开计算器"

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            probs = {"addressed_to_agent": 0.9, "backchannel": 0.05, "intent_complete": 0.9}
            return [Answer(q.name, q.kind, probability=probs.get(q.name, 0.9)) for q in questions]

    loud = (int(12000)).to_bytes(2, "little", signed=True) * 480
    silence = b"\x00\x00" * 480
    barges, intents = [], []
    pipe = VoicePipeline(
        FakeSTT(),
        FakeDecider(),
        on_intent=intents.append,
        on_speech_start=lambda: barges.append(1),
        is_speaking=lambda: True,
        spoken_text=lambda: "我叫 Skywalk，很高兴和你聊天！",
    )
    mid_utterance_barged = []

    async def chunks():
        for _ in range(20):
            yield loud, 16000
        mid_utterance_barged.append(bool(barges))
        for _ in range(20):
            yield silence, 16000

    asyncio.run(pipe.run(chunks()))
    assert mid_utterance_barged == [False]  # waits for the transcript, so echo can be filtered
    assert len(barges) == 1
    assert "打开计算器" in intents


def test_voice_pipeline_short_command_barges_in_after_decision():
    from skywalk.core.audio.voice import VoicePipeline
    from skywalk.core.decide.base import Answer

    class FakeSTT:
        name = "fake"

        async def transcribe(self, pcm, rate):
            return "停"

    class FakeDecider:
        name = "fake"

        async def decide(self, questions, text="", images=(), state=None):
            probs = {"addressed_to_agent": 0.1, "backchannel": 0.05}
            return [Answer(q.name, q.kind, probability=probs.get(q.name, 0.1)) for q in questions]

    barges, backs = [], []
    pipe = VoicePipeline(
        FakeSTT(),
        FakeDecider(),
        on_backchannel=backs.append,
        on_speech_start=lambda: barges.append(1),
        is_speaking=lambda: True,
    )
    asyncio.run(pipe.run(_voice_chunks_text("停")))
    assert len(barges) == 1  # not stopped at speech start; stopped after decider
    assert not backs

import asyncio
import time
from types import SimpleNamespace

from skywalk.core.brain.loop import Brain, BrainConfig
from skywalk.core.safety import KillSwitch


class _Provider:
    name = "fake"

    def __init__(self, gate, first_ready):
        self.gate = gate
        self.first_ready = first_ready

    def stream(self, messages, **kwargs):
        return self._gen()

    async def _gen(self):
        yield "第一"
        yield "句。"
        self.first_ready.set()
        await self.gate.wait()
        yield "第二句。"


def _brain(provider, **kwargs):
    executor = SimpleNamespace(killswitch=KillSwitch(), release_all=lambda: [])
    return Brain(
        provider=provider,
        decider=None,
        ring=SimpleNamespace(),
        executor=executor,
        gate=SimpleNamespace(),
        clock=SimpleNamespace(now=time.monotonic),
        config=BrainConfig(dry_run=True),
        printer=lambda msg: None,
        **kwargs,
    )


def test_run_chat_speaks_before_model_finishes():
    async def run():
        gate = asyncio.Event()
        first_ready = asyncio.Event()
        seen = []
        consumers = []

        def speak_stream(chunks):
            async def consume():
                async for chunk in chunks:
                    seen.append(chunk)

            consumers.append(asyncio.create_task(consume()))

        brain = _brain(_Provider(gate, first_ready), speak_stream=speak_stream)
        chat = asyncio.create_task(brain.run_chat("给我讲个故事"))
        await asyncio.wait_for(first_ready.wait(), 1.0)
        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.01)
        # The model is still blocked on gate, yet the first sentence already
        # reached TTS/bubble.
        assert "".join(seen) == "第一句。"
        assert not chat.done()
        gate.set()
        result = await asyncio.wait_for(chat, 1.0)
        await asyncio.gather(*consumers)
        return result, "".join(seen)

    result, spoken = asyncio.run(run())
    assert result.status == "asked"
    assert result.summary == "第一句。第二句。"
    assert spoken == "第一句。第二句。"


def test_speaker_speaks_stream_and_stays_reusable():
    from skywalk.core.audio.tts import Speaker

    class StreamTTS:
        def __init__(self):
            self.seen = []

        async def play(self, text, volume=1.0):
            if isinstance(text, str):
                self.seen.append(("str", text))
                return
            self.seen.append(("stream", "".join([c async for c in text])))

    async def run():
        fake = StreamTTS()
        speaker = Speaker(fake)

        async def chunks():
            yield "你好。"
            yield "世界。"

        speaker.say_stream(chunks())
        speaker.say("完成。")
        await speaker.drain(1.0)
        await speaker.aclose()
        return fake.seen

    assert asyncio.run(run()) == [("stream", "你好。世界。"), ("str", "完成。")]


def test_speaker_stream_is_cancelled_by_interrupt():
    from skywalk.core.audio.tts import Speaker

    class BlockingTTS:
        def __init__(self):
            self.started = False

        async def play(self, text, volume=1.0):
            self.started = True
            async for _ in text:
                await asyncio.sleep(5)

    async def run():
        fake = BlockingTTS()
        speaker = Speaker(fake)

        async def chunks():
            yield "很长的故事。"
            await asyncio.sleep(5)
            yield "后面。"

        speaker.say_stream(chunks())
        for _ in range(50):
            if fake.started:
                break
            await asyncio.sleep(0.01)
        speaker.interrupt()
        assert speaker._closed is False
        await speaker.aclose()
        return fake.started

    assert asyncio.run(run()) is True

import asyncio
import time
from types import SimpleNamespace

import skywalk.core.brain.loop as loop_mod
from skywalk.core.brain.loop import Brain, BrainConfig
from skywalk.core.safety import KillSwitch


class _Frame:
    def __init__(self, seq: int):
        self.seq = seq
        self.changed = True
        self.meta = {}
        self.width = 1920
        self.height = 1200
        self.t = time.monotonic()


class _Ring:
    def __init__(self):
        self.frames = [_Frame(1)]
        self.changes = 0
        self.last_changed_t = None

    def newest(self):
        return self.frames[-1]

    def latest(self, n=1):
        return self.frames[-n:]

    async def wait_change_after(self, t, timeout, client_t=None):
        return self.frames[-1]


def _brain(ring):
    killswitch = KillSwitch()
    executor = SimpleNamespace(killswitch=killswitch, release_all=lambda: [])
    return Brain(
        provider=SimpleNamespace(name="x"),
        decider=None,
        ring=ring,
        executor=executor,
        gate=SimpleNamespace(),
        clock=SimpleNamespace(now=time.monotonic),
        config=BrainConfig(dry_run=False),
    )


def test_settle_waits_until_screen_stops_changing(monkeypatch):
    monkeypatch.setattr(loop_mod, "SETTLE_QUIET_S", 0.05)
    ring = _Ring()
    brain = _brain(ring)
    brain._last_dispatch_t = 0.0
    brain._changes_at_mutation = 0

    async def run():
        async def changes():
            for _ in range(3):
                await asyncio.sleep(0.03)
                ring.frames.append(_Frame(ring.frames[-1].seq + 1))
                ring.changes += 1

        task = asyncio.create_task(changes())
        t0 = time.monotonic()
        await brain._settle()
        elapsed = time.monotonic() - t0
        await task
        return elapsed

    elapsed = asyncio.run(run())
    # The first changed frame arrives immediately, but settle must outlast
    # the followed-on animation frames before the next planner turn.
    assert elapsed >= 0.14
    assert ring.changes == 3
    assert ring.newest().seq == 4


def test_early_done_judges_the_settled_frame(monkeypatch):
    monkeypatch.setattr(loop_mod, "SETTLE_QUIET_S", 0.03)
    ring = _Ring()
    brain = _brain(ring)
    brain.task = "关闭计算器"
    brain._last_dispatch_t = 0.0
    seen = []

    class _Decider:
        async def decide(self, questions, *, text, images):
            seen.append(images[-1].seq)
            return [SimpleNamespace(probability=0.99, latency_ms=1.0)]

    brain.decider = _Decider()

    async def run():
        async def changes():
            for _ in range(2):
                await asyncio.sleep(0.02)
                ring.frames.append(_Frame(ring.frames[-1].seq + 1))
                ring.changes += 1

        task = asyncio.create_task(changes())
        p = await brain._early_done()
        await task
        return p

    assert asyncio.run(run()) == 0.99
    assert seen == [3]

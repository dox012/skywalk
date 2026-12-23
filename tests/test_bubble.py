from skywalk.core.bubble import Bubble, speech_text
from skywalk import cli as sw_cli


def _bare_bubble():
    b = object.__new__(Bubble)
    b._lines = []
    b._streaming = False
    return b


def test_bubble_streaming_answer_stays_one_entry():
    b = _bare_bubble()
    b._apply_speech_event("stream_start", "")
    b._apply_speech_event("stream_chunk", "从前")
    b._apply_speech_event("stream_chunk", "有个老人。")
    b._apply_speech_event("stream_end", "从前  有个老人。")
    assert b._lines == [("assistant", "从前 有个老人。")]
    assert b._streaming is False


def test_bubble_empty_stream_adds_no_entry():
    b = _bare_bubble()
    b._apply_speech_event("stream_start", "")
    b._apply_speech_event("stream_end", "   ")
    assert b._lines == []


def test_bubble_normal_speech_after_stream_is_separate():
    b = _bare_bubble()
    b._apply_speech_event("stream_start", "")
    b._apply_speech_event("stream_chunk", "第一句。")
    b._apply_speech_event("stream_end", "第一句。")
    b._apply_speech_event("assistant", "第二句。")
    assert b._lines == [("assistant", "第一句。"), ("assistant", "第二句。")]


def test_bubble_shared_button_switches_between_send_and_square_stop():
    class Label:
        def __init__(self):
            self.cfg = {}

        def config(self, **kwargs):
            self.cfg.update(kwargs)

    b = _bare_bubble()
    b.action_btn = Label()
    b.root = object()
    b._busy = False
    calls = []
    b._submit_clicked = lambda: calls.append("send")
    b._interrupt_clicked = lambda: calls.append("interrupt")

    b.set_busy(False)
    assert b.action_btn.cfg["text"] == "发送"
    b._action_clicked()
    b.set_busy(True)
    assert b.action_btn.cfg["text"] == "■"
    assert b.action_btn.cfg["bg"] == "#b91c1c"
    b._action_clicked()
    assert calls == ["send", "interrupt"]


def test_bubble_speech_text_normalizes_and_bounds():
    assert speech_text("  你好，\n  世界  ") == "你好， 世界"
    assert speech_text("") == ""
    long = speech_text("字" * 2200)
    assert len(long) == 2000 and long.endswith("…")


def test_skywalk_no_bubble_is_forwarded(tmp_path):
    args = sw_cli.build_parser().parse_args(["--no-bubble", "--dry-run"])
    assert "--no-bubble" in sw_cli.build_argv(args, tmp_path / "c.toml")

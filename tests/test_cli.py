from pathlib import Path

import pytest

from skywalk import __version__, cli


def parse(argv):
    return cli.build_parser().parse_args(argv)


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        parse(["--version"])
    assert e.value.code == 0
    assert f"skywalk {__version__}" in capsys.readouterr().out


def test_config_is_created_once_and_has_windows_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path / "home"))
    path = cli.ensure_config()
    assert path == tmp_path / "home" / "config.toml"
    text = path.read_text(encoding="utf-8")
    assert 'provider = "deepseek:deepseek-flash"' in text
    assert 'decider = "structured:deepseek:deepseek-flash"' in text
    assert 'stt = "deepseek:asr"' in text
    assert "max_edge = 1920" in text and "max_turns = 6" in text
    assert str((tmp_path / "home" / "data").resolve().as_posix()) in text
    # A user-edited config is never overwritten.
    path.write_text("max_edge = 1280\n", encoding="utf-8")
    assert cli.ensure_config() == path
    assert path.read_text(encoding="utf-8") == "max_edge = 1280\n"


def test_default_is_a_live_continuous_voice_loop(tmp_path):
    cfg = tmp_path / "config.toml"
    argv = cli.build_argv(parse([]), cfg)
    assert argv[:3] == ["run", "--config", str(cfg)]
    assert "--voice" in argv and "--loop" in argv
    assert "--live" in argv and "--yes-live" in argv
    assert "--history-turns" in argv and argv[argv.index("--history-turns") + 1] == "6"
    assert "--text" not in argv and "--dry-run" not in argv


def test_text_and_dry_run_do_not_loop_or_inject(tmp_path):
    argv = cli.build_argv(parse(["--text", "hi", "--dry-run"]), tmp_path / "c.toml")
    assert "--text" in argv and argv[argv.index("--text") + 1] == "hi"
    assert "--live" not in argv and "--voice" not in argv and "--loop" not in argv


def test_voice_file_is_one_shot(tmp_path):
    argv = cli.build_argv(parse(["--voice-file", "a.wav", "--dry-run"]), tmp_path / "c.toml")
    assert "--voice-file" in argv and "--loop" not in argv


def test_explicit_options_are_forwarded(tmp_path):
    args = parse([
        "--provider", "openai:gpt-6-luna",
        "--decider", "openai:gpt-6-luna",
        "--stt", "openai:gpt-4o-mini-transcribe",
        "--max-turns", "9",
        "--history-turns", "2",
        "--history-file", "h.json",
        "--no-confirm",
        "--quiet",
        "--display", "2",
        "--key-env", "deepseek=MY_DS",
        "--", "--no-tap",
    ])
    argv = cli.build_argv(args, tmp_path / "c.toml")
    for pair in (
        ["--provider", "openai:gpt-6-luna"],
        ["--decider", "openai:gpt-6-luna"],
        ["--stt", "openai:gpt-4o-mini-transcribe"],
        ["--max-turns", "9"],
        ["--history-turns", "2"],
        ["--history-file", "h.json"],
        ["--no-confirm"],
        ["--quiet"],
        ["--display", "2"],
        ["--key-env", "deepseek=MY_DS"],
        ["--no-tap"],
    ):
        joined = " ".join(argv)
        assert " ".join(pair) in joined, pair


def test_max_edge_becomescore_env(tmp_path):
    args = parse(["--max-edge", "1280", "--dry-run"])
    env = cli.build_env(args, base={"PATH": "x"})
    assert env["SKYWALK_MAX_EDGE"] == "1280"
    assert cli.build_env(parse(["--dry-run"]), base={"PATH": "x"}) == {"PATH": "x"}


def test_missing_deepseek_key_gives_a_clear_hint(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SKYWALK_NO_KEY_PROMPT", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    called = []
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: called.append(argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi"]) == 2
    err = capsys.readouterr().err
    assert "DEEPSEEK_API_KEY is not set" in err and "PowerShell" in err
    assert called == []


def test_saved_deepseek_key_starts_without_environment(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("SKYWALK_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("SKYWALK_NO_KEY_PROMPT", "1")
    saved = cli.save_saved_key("sk-saved-key", home=home)
    assert saved == home / "credentials.json"
    assert cli.load_saved_key(home=home) == "sk-saved-key"
    captured = {}
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: captured.update(argv=argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi"]) == 0
    assert captured["argv"][0] == "run"


def test_first_run_prompt_saves_key_for_next_double_click(monkeypatch, tmp_path, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("SKYWALK_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_can_prompt_for_key", lambda: True)
    monkeypatch.setattr(cli, "prompt_for_api_key", lambda home=None: "sk-typed-key")
    called = []
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: called.append(argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi"]) == 0
    assert called
    assert cli.load_saved_key(home=home) == "sk-typed-key"


def test_cancelled_key_prompt_still_gives_hint(monkeypatch, tmp_path, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("SKYWALK_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_can_prompt_for_key", lambda: True)
    monkeypatch.setattr(cli, "prompt_for_api_key", lambda home=None: None)
    called = []
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: called.append(argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi"]) == 2
    assert "DEEPSEEK_API_KEY is not set" in capsys.readouterr().err
    assert called == []


def test_missing_key_accepts_key_env_alias(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("MY_DS_KEY", "sk-test")
    captured = {}
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: captured.update(argv=argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi", "--key-env", "deepseek=MY_DS_KEY"]) == 0
    assert captured["argv"][0] == "run"


def test_main_delegates_tocore_with_config(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    captured = {}

    def fakecore_main(argv):
        captured["argv"] = argv
        return 7

    monkeypatch.setattr("skywalk.core.cli.main", fakecore_main)
    assert cli.main(["--dry-run", "--text", "hello"]) == 7
    argv = captured["argv"]
    assert argv[0] == "run" and "--text" in argv
    assert str(tmp_path / "home" / "config.toml") in argv
    assert cli.ensure_config().is_file()


def test_custom_config_skips_the_default_key_check(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    custom = tmp_path / "custom.toml"
    custom.write_text('provider = "fake:demo"\n', encoding="utf-8")
    captured = {}
    monkeypatch.setattr("skywalk.core.cli.main", lambda argv: captured.update(argv=argv) or 0)
    assert cli.main(["--dry-run", "--text", "hi", "--config", str(custom)]) == 0
    assert str(custom) in captured["argv"]


def test_tts_volume_is_forwarded(tmp_path):
    argv = cli.build_argv(parse(["--tts-volume", "0.35", "--dry-run"]), tmp_path / "c.toml")
    assert argv[argv.index("--tts-volume") + 1] == "0.35"


def test_skywalk_home_env_overrides_default(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYWALK_HOME", str(tmp_path))
    assert cli.skywalk_home() == tmp_path


def test_skywalk_cmd_uses_its_own_venv_or_system_python():
    cmd = Path(__file__).resolve().parents[1] / "skywalk.cmd"
    text = cmd.read_text(encoding="utf-8")
    assert ".venv\\Scripts\\python.exe" in text
    assert "..\\" not in text
    assert "-m skywalk %*" in text

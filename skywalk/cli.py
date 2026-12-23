"""Skywalk CLI entry point.

The core engine lives in ``skywalk.core``. This wrapper supplies Windows-friendly
defaults and creates ``~/.skywalk/config.toml`` so the user can start by voice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__

DEFAULT_PROVIDER = "deepseek:deepseek-flash"
DEFAULT_DECIDER = "structured:deepseek:deepseek-flash"
DEFAULT_STT = "deepseek:asr"
DEFAULT_TTS = "deepseek:tts"

# Written once to ~/.skywalk/config.toml; the user can edit it afterwards.
CONFIG_TEMPLATE = """# Skywalk defaults (read by Skywalk via --config).
data_dir = "{data_dir}"
runs_dir = "{runs_dir}"
max_edge = 1920          # 1280 was too blurry for small file-tree rows
max_turns = 6
provider = "{provider}"
decider = "{decider}"
stt = "{stt}"
tts = "{tts}"
tts_voice = "stella"
tts_volume = 0.5
bubble = true
"""


def skywalk_home() -> Path:
    raw = os.environ.get("SKYWALK_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".skywalk"


def _saved_key_path(home: Path | None = None) -> Path:
    return (home or skywalk_home()) / "credentials.json"


def load_saved_key(home: Path | None = None) -> str | None:
    """The DeepSeek key saved by the first-run dialog, if any."""
    try:
        data = json.loads(_saved_key_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    key = data.get("deepseek_api_key") if isinstance(data, dict) else None
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def save_saved_key(key: str, home: Path | None = None) -> Path:
    """Save the DeepSeek key locally so a double-click starts without env setup."""
    path = _saved_key_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"deepseek_api_key": key.strip()}, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    return path


def _can_prompt_for_key() -> bool:
    if os.environ.get("SKYWALK_NO_KEY_PROMPT"):
        return False
    if getattr(sys, "frozen", False):
        return True
    try:
        return bool(sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty())
    except Exception:
        return False


def prompt_for_api_key(home: Path | None = None) -> str | None:
    """Small topmost dialog shown on first double-click when no key is saved."""
    try:
        import tkinter as tk
    except Exception:
        return None
    try:
        root = tk.Tk()
    except Exception:
        return None
    root.title("Skywalk 首次设置")
    root.resizable(False, False)
    root.configure(bg="#0f0f10")
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    result = {"key": None}
    card = tk.Frame(root, bg="#0f0f10", padx=20, pady=18)
    card.pack(fill="both", expand=True)
    tk.Label(
        card, text="请输入 DeepSeek API Key", bg="#0f0f10", fg="#f4f4f5", font=("Segoe UI", 12, "bold")
    ).pack(anchor="w")
    path = _saved_key_path(home)
    tk.Label(
        card,
        text=f"只需输入一次，保存在本机 {path}\n以后双击 skywalk.exe 会直接启动。",
        bg="#0f0f10",
        fg="#9ca3af",
        font=("Segoe UI", 9),
        justify="left",
    ).pack(anchor="w", pady=(6, 10))
    entry = tk.Entry(
        card,
        show="*",
        width=46,
        bg="#1c1c1f",
        fg="#f4f4f5",
        insertbackground="#f4f4f5",
        relief="flat",
        highlightthickness=1,
        highlightbackground="#2f2f33",
        highlightcolor="#60a5fa",
        font=("Segoe UI", 10),
    )
    entry.pack(fill="x", ipady=4)
    error = tk.Label(card, text="", bg="#0f0f10", fg="#f87171", font=("Segoe UI", 9))
    error.pack(anchor="w", pady=(4, 6))

    def submit(_event=None):
        key = entry.get().strip()
        if not key:
            error.config(text="API Key 不能为空")
            return "break"
        result["key"] = key
        root.destroy()
        return "break"

    def cancel(_event=None):
        root.destroy()
        return "break"

    buttons = tk.Frame(card, bg="#0f0f10")
    buttons.pack(fill="x")
    tk.Button(
        buttons, text="取消", command=cancel, bg="#1c1c1f", fg="#d4d4d8", relief="flat", padx=14, pady=4
    ).pack(side="right")
    tk.Button(
        buttons,
        text="保存并启动",
        command=submit,
        bg="#f4f4f5",
        fg="#111111",
        relief="flat",
        padx=14,
        pady=4,
        font=("Segoe UI", 9, "bold"),
    ).pack(side="right", padx=(0, 8))
    entry.bind("<Return>", submit)
    root.bind("<Escape>", cancel)
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    x = max(0, (root.winfo_screenwidth() - w) // 2)
    y = max(0, (root.winfo_screenheight() - h) // 3)
    root.geometry(f"+{x}+{y}")
    root.after(50, lambda: (entry.focus_force(), entry.focus_set()))
    root.mainloop()
    return result["key"]


def ensure_config(home: Path | None = None) -> Path:
    """Create ~/.skywalk/config.toml on first run; never overwrite it."""
    home = home or skywalk_home()
    path = home / "config.toml"
    if path.is_file():
        return path
    home.mkdir(parents=True, exist_ok=True)
    data_dir = (home / "data").resolve().as_posix()
    runs_dir = (home / "runs").resolve().as_posix()
    path.write_text(
        CONFIG_TEMPLATE.format(
            data_dir=data_dir,
            runs_dir=runs_dir,
            provider=DEFAULT_PROVIDER,
            decider=DEFAULT_DECIDER,
            stt=DEFAULT_STT,
            tts=DEFAULT_TTS,
        ),
        encoding="utf-8",
    )
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skywalk",
        description="Skywalk — Windows voice desktop agent.",
    )
    p.add_argument("--version", action="version", version=f"skywalk {__version__}")
    p.add_argument("--text", metavar="TASK", help="one task instead of the continuous voice loop")
    p.add_argument("--voice-file", metavar="WAV", help="one request from a WAV file instead of the microphone loop")
    p.add_argument("--dry-run", action="store_true", help="plan only; do not move the mouse or type")
    p.add_argument("--no-confirm", action="store_true", help="accepted for compatibility; confirmations are off")
    p.add_argument("--provider", help=f"planner model (default {DEFAULT_PROVIDER})")
    p.add_argument("--decider", help=f"decision model (default {DEFAULT_DECIDER})")
    p.add_argument("--stt", help=f"speech-to-text (default {DEFAULT_STT})")
    p.add_argument("--tts", choices=["deepseek:tts", "off"], help=f"speech output (default {DEFAULT_TTS}; off disables)")
    p.add_argument("--tts-voice", choices=["stella", "tide"], help="DeepSeek TTS voice (default stella)")
    p.add_argument("--tts-volume", type=float, metavar="0-1", help="TTS playback volume (default 0.5)")
    p.add_argument("--no-bubble", action="store_true", help="disable the floating debug bubble")
    p.add_argument("--max-edge", type=int, metavar="PX", help="screenshot long edge in pixels (default 1920)")
    p.add_argument("--max-turns", type=int, help="planner turn limit per task (default 6)")
    p.add_argument("--history-turns", type=int, default=6, metavar="N", help="earlier voice tasks the planner sees (default 6)")
    p.add_argument("--history-file", metavar="PATH", help="voice history JSON file (default <data_dir>/voice-history.json)")
    p.add_argument("--config", metavar="TOML", help="use this Skywalk config instead of ~/.skywalk/config.toml")
    p.add_argument("--key-env", action="append", metavar="VENDOR=ENV", help="read VENDOR's key from env var ENV")
    p.add_argument("--display", type=int, help="0 = display under cursor, N = Nth display")
    p.add_argument("--fps", type=float, help="capture frames per second")
    p.add_argument("--quiet", action="store_true", help="hide mapped OS events")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="extra arguments for the core engine (after --)")
    return p


def build_argv(args: argparse.Namespace, config_path: Path) -> list[str]:
    """Translate Skywalk options to core engine `run` arguments."""
    argv = ["run", "--config", str(config_path)]
    if args.text is not None:
        argv += ["--text", args.text]
    elif args.voice_file is not None:
        argv += ["--voice-file", args.voice_file]
    else:
        argv += ["--voice", "--loop", "--history-turns", str(args.history_turns)]
        if args.history_file:
            argv += ["--history-file", args.history_file]
    if not args.dry_run:
        # Default to really acting.
        argv += ["--live", "--yes-live"]
    if args.no_confirm:
        argv += ["--no-confirm"]
    for flag, value in (
        ("--provider", args.provider),
        ("--decider", args.decider),
        ("--stt", args.stt),
        ("--tts", args.tts),
        ("--tts-voice", args.tts_voice),
        ("--tts-volume", args.tts_volume),
        ("--max-turns", args.max_turns),
        ("--display", args.display),
        ("--fps", args.fps),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if args.key_env:
        for pair in args.key_env:
            argv += ["--key-env", pair]
    if args.quiet:
        argv += ["--quiet"]
    if args.no_bubble:
        argv += ["--no-bubble"]
    extra = list(args.extra or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    argv += extra
    return argv


def build_env(args: argparse.Namespace, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    if args.max_edge is not None:
        env["SKYWALK_MAX_EDGE"] = str(args.max_edge)
    return env


def missing_key_message(provider: str, env: dict[str, str], key_envs: list[str] | None) -> str | None:
    """A friendly hint when the default DeepSeek key is not in the environment."""
    vendor = provider.split(":", 1)[0].strip().lower()
    if vendor != "deepseek":
        return None
    names = ["DEEPSEEK_API_KEY"]
    for pair in key_envs or []:
        v, _, name = pair.partition("=")
        if v.strip().lower() == "deepseek" and name.strip():
            names.insert(0, name.strip())
    if any(env.get(name) for name in names):
        return None
    return (
        "Skywalk: DEEPSEEK_API_KEY is not set.\n"
        '  PowerShell:  $env:DEEPSEEK_API_KEY = "sk-..."\n'
        "  cmd.exe:     set DEEPSEEK_API_KEY=sk-...\n"
        "Then run `skywalk` again (or pass --provider for another model)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from .core.cli import main as core_main
    except ImportError as exc:
        print(f"Skywalk could not load its core engine: {exc}", file=sys.stderr)
        return 2

    config_path = Path(args.config).expanduser() if args.config else ensure_config()
    env = build_env(args)
    provider = args.provider or DEFAULT_PROVIDER
    if args.config is None:
        if not env.get("DEEPSEEK_API_KEY"):
            if saved := load_saved_key():
                env["DEEPSEEK_API_KEY"] = saved
        if hint := missing_key_message(provider, env, args.key_env):
            key = prompt_for_api_key() if _can_prompt_for_key() else None
            if key:
                try:
                    save_saved_key(key)
                except OSError as exc:
                    print(f"Skywalk: could not save API key ({exc})", file=sys.stderr)
                env["DEEPSEEK_API_KEY"] = key
            else:
                print(hint, file=sys.stderr)
                return 2

    os.environ.update(env)
    return core_main(build_argv(args, config_path))

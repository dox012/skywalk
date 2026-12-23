"""Typed configuration from TOML + environment + CLI overrides.

Lookup order (later wins): defaults, config file, SKYWALK_* environment
variables, CLI flags. API keys are never stored in config: `key_envs` names
the environment variable that holds each key.
"""

from __future__ import annotations

import ipaddress
import math
import os
import sys
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_KEY_ENVS: dict[str, list[str]] = {
    "deepseek": ["DEEPSEEK_API_KEY"],
    "openai-compatible": ["OPENAI_COMPATIBLE_API_KEY"],
    "ollama": ["OLLAMA_API_KEY"],
}
DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "vllm": "http://localhost:8000/v1",
    "openai-compatible": "http://localhost:8000/v1",
}
MAX_CONFIG_BYTES = 1024 * 1024
CWD_CONFIG = Path("skywalk.toml")
CWD_CONFIG_UNTRUSTED = frozenset(
    {"base_urls", "keys", "key_envs", "provider", "decider", "stt", "risk_check", "risk_threshold",
     "risk_timeout_s", "confirmations", "data_dir", "runs_dir"}
)
DEFAULT_MAX_TURNS = 6
DRIVE_MAX_TURNS = 10


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    name = host.strip("[]").lower().rstrip(".")
    if name == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def check_base_url(vendor: str, url: str) -> None:
    """Refuse credentials in the URL, or cleartext http to a non-local host."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        raise ValueError(f"base URL for {vendor!r} is not a valid URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"base URL for {vendor!r} must not contain credentials")
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"base URL for {vendor!r} must be an http:// or https:// URL")
    cleartext_ok = os.environ.get("SKYWALK_ALLOW_CLEARTEXT_BASE_URL") == "1"
    if parts.scheme == "http" and not _is_loopback(host) and not cleartext_ok:
        raise ValueError(
            f"base URL for {vendor!r} uses cleartext http:// to {host!r}; use https://, a local tunnel, "
            "or set SKYWALK_ALLOW_CLEARTEXT_BASE_URL=1"
        )


class ConfigError(ValueError):
    """A config file could not be opened or parsed."""


@dataclass
class Config:
    provider: str = "deepseek:deepseek-flash"
    decider: str = "structured:deepseek:deepseek-flash"
    dry_run: bool = True

    # capture
    max_edge: int = 1920
    fps: float = 4.0
    jpeg_quality: int = 70
    change_threshold: float = 1.5
    heartbeat_s: float = 2.0
    ring_size: int = 8
    display: int = 0

    # brain
    max_turns: int = 0
    max_seconds: float = 120.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    coordinate_space: str = "auto"

    # safety
    risk_threshold: float = 0.6
    risk_timeout_s: float = 2.5
    risk_check: str = "mutating"
    risk_fast_path: bool = True
    confirmations: bool = True

    # voice
    stt: str = "deepseek:asr"
    stt_language: str = ""
    partial_every_s: float = 1.0
    tts: str = "deepseek:tts"
    tts_voice: str = "stella"
    tts_volume: float = 0.5
    bubble: bool = True

    # local OpenAI-compatible servers (ollama / lmstudio / vllm)
    ollama: dict[str, Any] = field(default_factory=dict)
    reasoning_effort: str = ""

    # storage
    runs_dir: str = "runs"
    data_dir: str = str(Path.home() / ".skywalk")
    log_sessions: bool = False

    key_envs: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KEY_ENVS.items()})
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))

    named: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)
    kept_local: list[str] = field(default_factory=list, repr=False, compare=False)
    provider_note: str = field(default="", repr=False, compare=False)

    def api_key(self, vendor: str) -> str | None:
        for name in self.key_envs.get(vendor, []):
            value = os.environ.get(name)
            if value:
                return value
        return None

    def base_url(self, vendor: str) -> str:
        url = self.base_url_unchecked(vendor)
        if url:
            check_base_url(vendor, url)
        return url

    def base_url_unchecked(self, vendor: str) -> str:
        env = os.environ.get(f"SKYWALK_{vendor.upper().replace('-', '_')}_BASE_URL")
        return (env or self.base_urls.get(vendor) or "").rstrip("/")

    def ollama_think(self, model: str) -> bool:
        think = self.ollama.get("think", False)
        if isinstance(think, list):
            return model in think
        return think is True

    def set_key_env(self, vendor: str, env_name: str) -> None:
        from .redact import remember_env

        remember_env(env_name)
        envs = self.key_envs.setdefault(vendor, [])
        if env_name in envs:
            envs.remove(env_name)
        envs.insert(0, env_name)

    def turns_for(self, mode: str) -> int:
        if self.max_turns > 0:
            return self.max_turns
        return DRIVE_MAX_TURNS if mode == "drive" else DEFAULT_MAX_TURNS

    def public_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["named"] = sorted(self.named)
        return out


def _checked(key: str, current: Any, value: Any) -> Any:
    if isinstance(current, bool):
        ok = isinstance(value, bool)
        expected = "a boolean"
    elif isinstance(current, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
        expected = "an integer"
    elif isinstance(current, float):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        expected = "a number"
        if ok:
            value = float(value)
    elif isinstance(current, str):
        ok, expected = isinstance(value, str), "a string"
    elif isinstance(current, list):
        ok, expected = isinstance(value, list) and all(isinstance(x, str) for x in value), "a list of strings"
    elif isinstance(current, dict):
        ok, expected = isinstance(value, dict), "a table"
    else:
        return value
    if not ok:
        raise ValueError(f"config {key!r} must be {expected}, got {value!r}")
    return value


def _checked_ollama(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"config 'ollama' must be a table, got {value!r}")
    think = value.get("think", False)
    if not (isinstance(think, bool) or (isinstance(think, list) and all(isinstance(m, str) for m in think))):
        raise ValueError(f"config 'ollama.think' must be true, false or a list of model names, got {think!r}")
    unknown = sorted(set(value) - {"think"})
    if unknown:
        raise ValueError(f"config 'ollama' has unknown keys: {', '.join(unknown)}")
    return dict(value)


INTERNAL_FIELDS = frozenset({"named", "kept_local", "provider_note"})


def _apply(cfg: Config, data: dict[str, Any]) -> set[str]:
    names = {f.name for f in fields(cfg)} - INTERNAL_FIELDS
    applied = set()
    for key, value in data.items():
        key = key.replace("-", "_")
        if key in names or key in ("keys", "ollama"):
            applied.add(key)
        if key in ("keys", "base_urls"):
            if not isinstance(value, dict) or not all(isinstance(item, str) for item in value.values()):
                raise ValueError(f"config {key!r} must be a table of strings")
            if key == "keys":
                for vendor, env_name in value.items():
                    cfg.set_key_env(vendor, env_name)
            else:
                cfg.base_urls.update(value)
        elif key == "ollama":
            cfg.ollama.update(_checked_ollama(value))
        elif key in names:
            setattr(cfg, key, _checked(key, getattr(cfg, key), value))
    return applied


def _coerce(current: Any, raw: str, env: str = "") -> Any:
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        try:
            return int(raw)
        except ValueError:
            raise ConfigError(f"{env or 'value'} must be an integer, got {raw!r}") from None
    if isinstance(current, float):
        try:
            value = float(raw)
        except ValueError:
            raise ConfigError(f"{env or 'value'} must be a number, got {raw!r}") from None
        if not math.isfinite(value):
            raise ConfigError(f"{env or 'value'} must be a finite number, got {raw!r}")
        return value
    return raw


def _untrusted(data: dict[str, Any]) -> dict[str, Any]:
    dropped = [k for k in data if str(k).replace("-", "_") in CWD_CONFIG_UNTRUSTED]
    if dropped:
        print(
            f"warning: ignoring {', '.join(dropped)} from ./{CWD_CONFIG} (use the user config or --config)",
            file=sys.stderr,
            flush=True,
        )
    return {k: v for k, v in data.items() if k not in dropped}


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None, *, app_provider: str | None = None
) -> Config:
    cfg = Config()
    named: set[str] = set()
    paths = [Path(path).expanduser()] if path is not None else ([CWD_CONFIG] if CWD_CONFIG.is_file() else [])
    for p in paths:
        if not p.is_file():
            if p.exists():
                raise ConfigError(f"cannot read config {p}: not a regular file")
            continue
        if p.stat().st_size > MAX_CONFIG_BYTES:
            raise ConfigError(f"cannot read config {p}: larger than {MAX_CONFIG_BYTES} bytes")
        try:
            data = tomllib.loads(p.read_bytes().decode("utf-8-sig"))
            if path is None and p == CWD_CONFIG:
                data = _untrusted(data)
            named |= _apply(cfg, data)
        except (OSError, ValueError) as exc:
            detail = exc.strerror if isinstance(exc, OSError) else str(exc)
            raise ConfigError(f"cannot read config {p}: {detail}") from exc
    for f in fields(cfg):
        if f.name in INTERNAL_FIELDS:
            continue
        raw = os.environ.get(f"SKYWALK_{f.name.upper()}")
        if raw is not None and not isinstance(getattr(cfg, f.name), dict):
            setattr(cfg, f.name, _coerce(getattr(cfg, f.name), raw, f"SKYWALK_{f.name.upper()}"))
            named.add(f.name)
    if overrides:
        named |= _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
    cfg.named = frozenset(named)
    if not cfg.data_dir.strip():
        raise ConfigError("data_dir cannot be blank (check SKYWALK_DATA_DIR or the config file)")
    if not cfg.runs_dir.strip():
        raise ConfigError("runs_dir cannot be blank (check --runs-dir, SKYWALK_RUNS_DIR or the config file)")
    if not 1 <= cfg.ring_size <= sys.maxsize:
        raise ConfigError(f"ring_size must be between 1 and {sys.maxsize}")
    if cfg.max_turns < 0:
        raise ConfigError("max_turns must be 0 or more")
    if cfg.frames_per_turn < 1:
        raise ConfigError("frames_per_turn must be at least 1")
    from .safety.egress import keep_local

    cfg.kept_local = keep_local(cfg)
    return cfg


def split_spec(spec: str) -> tuple[str, str]:
    """ "deepseek:deepseek-flash" -> ("deepseek", "deepseek-flash")."""
    vendor, sep, rest = spec.partition(":")
    if not sep:
        return vendor.strip().lower(), ""
    return vendor.strip().lower(), rest.strip()

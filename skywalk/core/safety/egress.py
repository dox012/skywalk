"""Keep local jobs local: when the planner runs on this computer, an unnamed
hosted decider and speech-to-text are not sent out just because a key exists."""

from __future__ import annotations

from urllib.parse import urlsplit

from ..config import Config, _is_loopback, split_spec

OFFLINE_DECIDERS = frozenset({"local", "heuristic", "none", "fake"})
OFFLINE_PROVIDERS = frozenset({"fake"})
SELF_HOSTED = frozenset({"openai-compatible", "ollama", "lmstudio", "vllm"})


def _loopback_server(cfg: Config, vendor: str) -> bool:
    try:
        url = cfg.base_url(vendor)
    except ValueError:
        return False
    return _is_loopback(urlsplit(url).hostname)


def is_local(kind: str, spec: str, cfg: Config) -> bool:
    """True when `spec` keeps everything on this computer."""
    vendor, rest = split_spec(spec)
    if kind == "decider":
        if vendor in OFFLINE_DECIDERS:
            return True
        if vendor == "structured":
            return bool(rest) and is_local("provider", rest, cfg)
        return vendor in SELF_HOSTED and _loopback_server(cfg, vendor)
    if vendor in OFFLINE_PROVIDERS:
        return True
    return vendor in SELF_HOSTED and _loopback_server(cfg, vendor)


def stt_is_local(spec: str, cfg: Config) -> bool:
    vendor, _ = split_spec(spec)
    if vendor in {"fake", "off"}:
        return True
    return vendor == "openai-compatible" and _loopback_server(cfg, vendor)


def keep_local(cfg: Config) -> list[str]:
    if not is_local("provider", cfg.provider, cfg):
        return []
    why = f"your model {cfg.provider} runs on this computer"
    notes = []
    if "decider" not in cfg.named and not is_local("decider", cfg.decider, cfg):
        notes.append(f"{why}, so the safety check uses the offline 'local' checker instead of {cfg.decider}")
        cfg.decider = "local"
    if "stt" not in cfg.named and not stt_is_local(cfg.stt, cfg):
        notes.append(f"{why}, so push to talk does not send your voice to {cfg.stt}")
        cfg.stt = "off"
    return notes

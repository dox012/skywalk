"""Scrub credentials from text before it is shown or logged."""

from __future__ import annotations

import os
import re

MARK = "[redacted]"
_MAX_SCAN = 64 * 1024
_MIN_SECRET_LEN = 8
_extra_envs: set[str] = set()

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(Bearer|Basic|Token|ApiKey)\s+[A-Za-z0-9._~+/=\-]{6,}", re.I), r"\1 " + MARK),
    (
        re.compile(
            r"(\b(?:x-api-key|x-goog-api-key|api[_-]?key|access[_-]?token|authorization)\"?\s*[:=]\s*\"?)"
            r"[^\s\"',;&}]{6,}",
            re.I,
        ),
        r"\1" + MARK,
    ),
    (
        re.compile(
            r"([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature)=)[^&\s\"'<>]+",
            re.I,
        ),
        r"\1" + MARK,
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), MARK),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}"), MARK),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), MARK),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"), MARK),
]
_TOKEN = re.compile(r"\S+")
_URL = re.compile(r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s'\"<>]+")
_KEYISH_RUN = re.compile(r"(?<![A-Za-z0-9_\-*+/=])[A-Za-z0-9_\-*+/=]{16,}(?![A-Za-z0-9_\-*+/=])")


def remember_env(name: str) -> None:
    if name:
        _extra_envs.add(name)


def configured_secrets() -> list[str]:
    from .config import DEFAULT_KEY_ENVS

    names = {n for envs in DEFAULT_KEY_ENVS.values() for n in envs} | _extra_envs
    names |= {k for k in os.environ if k.upper().endswith(("_API_KEY", "_KEY", "_TOKEN", "_SECRET"))}
    values = {os.environ.get(n, "") for n in names}
    return sorted((v for v in values if len(v) >= _MIN_SECRET_LEN), key=len, reverse=True)


def _scrub_url_credentials(match: re.Match[str]) -> str:
    token = match.group(0)
    start = token.find("://")
    at = token.rfind("@")
    if start < 0 or at < start + 3:
        return token
    return token[:start] + "://" + MARK + token[at:]


def redact(text: str, extra: tuple[str, ...] | list[str] = ()) -> str:
    """Replace configured key values, `extra` values, URL credentials and
    common token shapes with `[redacted]`."""
    if not text:
        return text
    text = text[:_MAX_SCAN]
    values = sorted({*configured_secrets(), *(v for v in extra if v and len(v) >= _MIN_SECRET_LEN)}, key=len, reverse=True)
    for value in values:
        if value in text:
            text = text.replace(value, MARK)
    if "://" in text:
        text = _TOKEN.sub(_scrub_url_credentials, text)
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text


def scrub_long_tokens(text: str) -> str:
    """Scrub long random-looking runs that look like keys (letters and digits
    mixed); words, UUIDs and ordinary identifiers stay readable."""
    if not text:
        return text

    def repl(m: re.Match[str]) -> str:
        run = m.group(0)
        if "****" in run or (sum(c.isdigit() for c in run) >= 2 and sum(c.isalpha() for c in run) >= 2):
            return MARK
        return run

    return _KEYISH_RUN.sub(repl, text[:_MAX_SCAN])


def redact_provider_text(text: str, extra: tuple[str, ...] | list[str] = ()) -> str:
    return scrub_long_tokens(redact(text, extra))


def _url_origin(match: re.Match[str]) -> str:
    from urllib.parse import urlsplit

    url = match.group(0).rstrip(".,;:!?")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return "[url]"
    if not host:
        return "[url]"
    rest = "/…" if parts.path.strip("/") or parts.query or parts.fragment else ""
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}{rest}"


def error_text(exc: BaseException, limit: int = 300) -> str:
    """One line naming what went wrong in `exc`, safe to show and log."""
    name = type(exc).__name__
    detail = str(exc).strip()
    if name == "JSONDecodeError":
        detail = f"the reply was not valid JSON ({detail})"
    text = detail if name == "ProviderError" and detail else f"{name}: {detail}" if detail else name
    text = _URL.sub(_url_origin, redact(text))
    return " ".join(text.split())[:limit]

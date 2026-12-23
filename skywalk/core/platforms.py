"""Platform for this Windows-only build."""

from __future__ import annotations

PLATFORMS = ("windows",)
PLATFORM_NAMES = {"windows": "Windows"}


def local_platform() -> str:
    return "windows"


def resolve_platform(platform: str | None) -> str:
    if platform in (None, "windows"):
        return "windows"
    raise ValueError(f"unsupported platform {platform!r}: this build runs on Windows only")

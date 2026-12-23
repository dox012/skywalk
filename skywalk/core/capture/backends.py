"""Screen grab backends: mss (Windows).

Each backend returns a PIL image already at the target size. The mss object is
thread-affine on Windows and capture runs on the Capturer thread, so one is
created per grab instead of shared.
"""

from __future__ import annotations

import sys

from PIL import Image

from ..types import DisplayGeometry
from .gate import downscale


class CaptureError(RuntimeError):
    pass


class MSSBackend:
    name = "mss"

    def __init__(self) -> None:
        import mss

        self._mss = mss.MSS

    def grab(self, display: DisplayGeometry, max_edge: int) -> Image.Image:
        region = {
            "left": int(display.x),
            "top": int(display.y),
            "width": int(display.width_pt),
            "height": int(display.height_pt),
        }
        with self._mss() as sct:
            shot = sct.grab(region)
        pixels = getattr(shot, "raw", None)
        if pixels is None:
            pixels = shot.bgra
        img = Image.frombytes("RGB", shot.size, pixels, "raw", "BGRX")
        return downscale(img, max_edge)


def make_backend(prefer: str = "auto"):
    if sys.platform != "win32":
        raise CaptureError("this build captures on Windows only")
    if prefer not in ("auto", "mss"):
        raise CaptureError(f"unknown capture backend {prefer} (Windows uses mss)")
    try:
        return MSSBackend()
    except Exception as exc:
        raise CaptureError(f"mss: {exc}") from exc

"""Pure-Pillow image helpers: downscale, JPEG encode and change gating."""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageStat

THUMB = (96, 60)


def fit_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Size with the long edge capped at max_edge, aspect kept, never upscaled."""
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return width, height
    s = max_edge / long_edge
    return max(1, round(width * s)), max(1, round(height * s))


def downscale(img: Image.Image, max_edge: int) -> Image.Image:
    size = fit_size(img.width, img.height, max_edge)
    if size == img.size:
        return img
    return img.resize(size, Image.Resampling.BILINEAR)


def encode_jpeg(img: Image.Image, quality: int = 70) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def thumbnail(img: Image.Image) -> Image.Image:
    return img.convert("L").resize(THUMB, Image.Resampling.BILINEAR)


def diff_score(a: Image.Image | None, b: Image.Image) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255. None -> 255."""
    if a is None:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


LOCAL_BLOCK = 8  # thumbnail pixels per block (96x60 -> 12x8 blocks)
LOCAL_THRESHOLD = 5.0


def local_diff_score(a: Image.Image | None, b: Image.Image, block: int = LOCAL_BLOCK) -> float:
    """The strongest mean absolute difference of one block of two gray
    thumbnails, 0..255. A small, real change (one digit, a checkbox tick,
    a button highlight) moves its block far more than the whole-screen mean
    score shows; a cursor blink or a single changed pixel stays well below
    LOCAL_THRESHOLD. None -> 255."""
    if a is None:
        return 255.0
    pa, pb = a.tobytes(), b.tobytes()
    w, h = a.size
    best = 0.0
    for by in range(0, h, block):
        for bx in range(0, w, block):
            total = 0
            count = 0
            for y in range(by, min(by + block, h)):
                row = y * w
                for x in range(bx, min(bx + block, w)):
                    total += abs(pa[row + x] - pb[row + x])
                    count += 1
            if count:
                best = max(best, total / count)
    return best


class ChangeGate:
    """Keep a frame when it differs enough from the last kept frame, or when
    `heartbeat_s` has passed so the model never works from a stale view.

    `threshold` is the whole-screen mean score; `local_threshold` catches a
    localized change that is too small for that mean (public: a calculator
    digit changing scored 1.08 against a threshold of 1.5, so `done` judged
    the click as changing nothing)."""

    def __init__(
        self,
        threshold: float = 1.5,
        heartbeat_s: float = 2.0,
        local_threshold: float = LOCAL_THRESHOLD,
    ):
        self.threshold = threshold
        self.heartbeat_s = heartbeat_s
        self.local_threshold = local_threshold
        self.last_thumb: Image.Image | None = None
        self.last_kept_t: float | None = None

    def check(self, img: Image.Image, t: float) -> tuple[bool, bool, float]:
        """Return (keep, changed, score)."""
        th = thumbnail(img)
        score = diff_score(self.last_thumb, th)
        local = local_diff_score(self.last_thumb, th)
        changed = score >= self.threshold or local >= self.local_threshold
        heartbeat = self.last_kept_t is None or (t - self.last_kept_t) >= self.heartbeat_s
        keep = changed or heartbeat
        if keep:
            self.last_thumb = th
            self.last_kept_t = t
        return keep, changed, score

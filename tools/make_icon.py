"""Generate Skywalk's icon assets (PNG, ICO and SVG).

Run from the repo root:
    .venv\\Scripts\\python.exe tools\\make_icon.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "skywalk" / "assets"
WORK = 1024


def _bezier(p0, p1, p2, p3, steps=160):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _s_path():
    # A rounded, flowing S / walking trail.
    segments = [
        ((724, 306), (650, 236), (428, 228), (336, 326)),
        ((336, 326), (246, 424), (336, 512), (512, 512)),
        ((512, 512), (688, 512), (790, 600), (716, 702)),
        ((716, 702), (640, 806), (398, 796), (306, 710)),
    ]
    pts = []
    for seg in segments:
        pts.extend(_bezier(*seg))
    return pts


def make_png() -> Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGBA", (WORK, WORK), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Rounded dark card with a vertical gradient.
    radius = 224
    mask = Image.new("L", (WORK, WORK), 0)
    ImageDraw.Draw(mask).rounded_rectangle((48, 48, 976, 976), radius=radius, fill=255)
    grad = Image.new("RGBA", (WORK, WORK))
    px = grad.load()
    for y in range(WORK):
        t = y / (WORK - 1)
        r = int(24 + (9 - 24) * t)
        g = int(34 + (9 - 34) * t)
        b = int(52 + (11 - 52) * t)
        for x in range(WORK):
            px[x, y] = (r, g, b, 255)
    canvas.paste(grad, (0, 0), mask)

    # Soft sky-blue glow in the top right.
    glow = Image.new("RGBA", (WORK, WORK), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((560, 90, 1010, 540), fill=(56, 189, 248, 115))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", (WORK, WORK), 0), mask))
    canvas = Image.alpha_composite(canvas, glow)

    # Border.
    border = Image.new("RGBA", (WORK, WORK), (0, 0, 0, 0))
    ImageDraw.Draw(border).rounded_rectangle((48, 48, 976, 976), radius=radius, outline=(63, 63, 70, 255), width=18)
    canvas = Image.alpha_composite(canvas, border)

    # Flowing S stroke mask (stamp circles so the thick stroke stays smooth).
    pts = _s_path()
    stroke_mask = Image.new("L", (WORK, WORK), 0)
    sd = ImageDraw.Draw(stroke_mask)
    r = 59
    for x, y in pts:
        sd.ellipse((x - r, y - r, x + r, y + r), fill=255)

    # Sky-to-white gradient inside the stroke.
    stroke_grad = Image.new("RGBA", (WORK, WORK))
    sp = stroke_grad.load()
    top = (56, 189, 248)
    bottom = (248, 250, 252)
    for y in range(WORK):
        t = y / (WORK - 1)
        col = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)) + (255,)
        for x in range(WORK):
            sp[x, y] = col
    stroke_grad.putalpha(stroke_mask)
    canvas = Image.alpha_composite(canvas, stroke_grad)

    # Small bright sun dot near the upper right end of the trail.
    dot = Image.new("RGBA", (WORK, WORK), (0, 0, 0, 0))
    ImageDraw.Draw(dot).ellipse((760, 176, 852, 268), fill=(224, 242, 254, 255))
    canvas = Image.alpha_composite(canvas, dot)

    out = ASSETS / "skywalk.png"
    master = canvas.resize((512, 512), Image.Resampling.LANCZOS)
    master.save(out)
    master.resize((64, 64), Image.Resampling.LANCZOS).save(ASSETS / "skywalk_64.png")
    master.resize((32, 32), Image.Resampling.LANCZOS).save(ASSETS / "skywalk_32.png")
    return out


def write_svg() -> Path:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#182234"/>
      <stop offset="1" stop-color="#09090b"/>
    </linearGradient>
    <linearGradient id="s" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#38bdf8"/>
      <stop offset="1" stop-color="#f8fafc"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.78" cy="0.31" r="0.42">
      <stop offset="0" stop-color="#38bdf8" stop-opacity="0.45"/>
      <stop offset="1" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="clip"><rect x="24" y="24" width="464" height="464" rx="112"/></clipPath>
  </defs>
  <rect x="24" y="24" width="464" height="464" rx="112" fill="url(#bg)"/>
  <g clip-path="url(#clip)">
    <circle cx="399" cy="159" r="215" fill="url(#glow)"/>
  </g>
  <rect x="24" y="24" width="464" height="464" rx="112" fill="none" stroke="#3f3f46" stroke-width="9"/>
  <path d="M 362 153 C 325 118 214 114 168 163 C 123 212 168 256 256 256 C 344 256 398 300 358 351 C 318 403 199 398 153 355"
        fill="none" stroke="url(#s)" stroke-width="59" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="403" cy="111" r="23" fill="#e0f2fe"/>
</svg>
"""
    out = ASSETS / "skywalk.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def write_ico(png: Path) -> Path:
    img = Image.open(png).convert("RGBA")
    out = ASSETS / "skywalk.ico"
    img.save(out, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return out


def main() -> None:
    png = make_png()
    svg = write_svg()
    ico = write_ico(png)
    print("wrote:", png, svg, ico, sep="\n  ")


if __name__ == "__main__":
    main()

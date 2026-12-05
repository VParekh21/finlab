"""A synthetic two-year receipt history, rendered as images, so the app can be tried before you've scanned anything.

Prices follow item-specific trends (eggs spike then fall, coffee and chocolate climb, bread barely moves),
so the demo basket's inflation differs from CPI the way a real household's does.
"""
from __future__ import annotations

import math
import random
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# name, base price (USD), annual drift, volatility, how often it's bought (0-1)
BASKET = [
    ("WHOLE MILK 1GAL", 3.89, 0.035, 0.02, 0.9), ("LARGE EGGS 12CT", 3.29, 0.0, 0.0, 0.8), ("SOURDOUGH BREAD", 4.49, 0.02, 0.015, 0.7),
    ("GROUND COFFEE 12OZ", 8.99, 0.16, 0.02, 0.35), ("BANANAS", 1.49, 0.03, 0.03, 0.85), ("GREEK YOGURT", 5.79, 0.04, 0.02, 0.6),
    ("CHEDDAR CHEESE 8OZ", 3.99, 0.03, 0.02, 0.45), ("CHICKEN BREAST", 9.49, 0.05, 0.03, 0.6), ("ROLLED OATS", 4.29, 0.01, 0.015, 0.3),
    ("ORANGE JUICE 52OZ", 4.99, 0.09, 0.03, 0.4), ("DARK CHOCOLATE", 3.49, 0.18, 0.02, 0.3), ("BUTTER 1LB", 4.79, 0.06, 0.03, 0.4),
    ("PASTA SPAGHETTI", 1.89, 0.0, 0.02, 0.4), ("TOMATOES", 2.99, 0.04, 0.06, 0.6), ("AVOCADO", 1.25, 0.05, 0.05, 0.5),
    ("OLIVE OIL 500ML", 8.49, 0.12, 0.02, 0.15), ("PAPER TOWELS", 6.99, 0.03, 0.01, 0.2), ("SPARKLING WATER", 4.99, 0.03, 0.01, 0.4),
]
STORES = ["GREENLEAF MARKET", "CITY FRESH GROCERS"]


def _egg_shock(t_months: float) -> float:
    """A bird-flu-style spike: +70% around month 9, decaying after."""
    return 1 + 0.7 * math.exp(-((t_months - 9) ** 2) / 8)


def price(name: str, base: float, drift: float, vol: float, t_months: float, rng: random.Random) -> float:
    p = base * math.exp(drift * t_months / 12 + rng.gauss(0, vol))
    if name.startswith("LARGE EGGS"):
        p *= _egg_shock(t_months)
    return max(0.49, math.floor(p * 10) / 10 + 0.09)  # prices end in .x9


def trips(months: int = 24, seed: int = 7, end: date | None = None) -> list[dict]:
    rng = random.Random(seed)
    end = end or date.today()
    start = end - timedelta(days=int(months * 30.4))
    out, d = [], start
    while d <= end:
        t = (d - start).days / 30.4
        items = []
        for name, base, drift, vol, freq in BASKET:
            if rng.random() < freq * 0.75:
                q = rng.choice([1, 1, 1, 2, 2, 3]) if base < 6 else 1
                items.append((name, q, price(name, base, drift, vol, t, rng)))
        if items:
            out.append({"date": d, "store": rng.choice(STORES), "items": items})
        d += timedelta(days=rng.choice([10, 12, 14, 14, 16, 18]))
    return out


def _font(size: int) -> ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Monaco.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render(trip: dict, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    f, fb = _font(22), _font(26)
    W = 620
    lines: list[tuple[str, ImageFont.ImageFont]] = [(trip["store"], fb), ("123 MAIN ST  ·  STORE 0418", f),
                                                    (trip["date"].strftime("%m/%d/%Y") + "   14:32", f), ("", f)]
    sub = 0.0
    for name, q, p in trip["items"]:
        tot = round(q * p, 2)
        sub += tot
        if q > 1:
            lines.append((f"{name:<22}{q} @ {p:.2f} {tot:>7.2f}", f))
        else:
            lines.append((f"{name:<30}{tot:>8.2f}", f))
    tax = round(sub * 0.0, 2)
    lines += [("", f), (f"{'SUBTOTAL':<30}{sub:>8.2f}", f), (f"{'TAX':<30}{tax:>8.2f}", f), (f"{'TOTAL':<30}{sub + tax:>8.2f}", fb),
              ("", f), ("VISA **** 4821", f), ("THANK YOU FOR SHOPPING", f)]
    H = 60 + 34 * len(lines)
    img = Image.new("L", (W, H), 250)
    dr = ImageDraw.Draw(img)
    y = 30
    for text, font in lines:
        dr.text((28, y), text, fill=rng.randint(15, 45), font=font)
        y += 34
    img = img.rotate(rng.uniform(-0.8, 0.8), expand=True, fillcolor=250).filter(ImageFilter.GaussianBlur(0.4))
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()

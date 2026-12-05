"""Receipt image → text (Tesseract) → structured line items."""
from __future__ import annotations

import difflib
import re
from datetime import date, datetime
from io import BytesIO

import pytesseract
from PIL import Image, ImageFilter, ImageOps

from .catalog import SKIP, category

PRICE = r"-?\$?\s?\d{1,4}[\.,]\d{2}"
LINE = re.compile(
    rf"^(?P<name>[A-Za-z][A-Za-z0-9 &'\-/\.%]*?[A-Za-z0-9%\)])\s+"
    rf"(?:(?P<qty>\d+(?:\.\d+)?)\s*(?P<unit>lb|kg|LB|KG)?\s*[@xX]\s*\$?(?P<each>\d{{1,4}}[\.,]\d{{2}})(?:\s*/\s*(?:lb|kg|ea))?\s+)?"
    rf"(?P<price>{PRICE})\s*[A-Z]?$"
)
DATES = [
    (re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2}|\d{2})\b"), "mdy"),
    (re.compile(r"\b(\d{1,2})-(\d{1,2})-(20\d{2})\b"), "dmy"),
]


def ocr(image_bytes: bytes) -> str:
    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("L")
    if img.width < 1000:
        s = 1000 / img.width
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    img = ImageOps.autocontrast(img).filter(ImageFilter.SHARPEN)
    return pytesseract.image_to_string(img, config="--psm 6")


def _num(s: str) -> float:
    return float(s.replace("$", "").replace(" ", "").replace(",", "."))


def parse_date(text: str) -> date | None:
    for rx, kind in DATES:
        m = rx.search(text)
        if not m:
            continue
        a, b, c = m.groups()
        try:
            if kind == "ymd":
                return date(int(a), int(b), int(c))
            y = int(c) + (2000 if len(c) == 2 else 0)
            return date(y, int(a), int(b)) if kind == "mdy" else date(y, int(b), int(a))
        except ValueError:
            continue
    return None


def clean_name(raw: str) -> str:
    n = raw.lower()
    n = re.sub(r"\b\d+(\.\d+)?\s?(oz|lb|lbs|kg|g|ml|l|ct|pk|pack|gal|dz|doz)\b", " ", n)
    n = re.sub(r"\b\w*\d\w*\b", " ", n)  # sizes OCR garbled into things like "120z" / "5202"
    n = re.sub(r"\b[il|]?(gal|oz|ct|lb|lbs|pk)\b", " ", n)  # "1GAL" read as "IGAL"
    n = re.sub(r"[^a-z &]", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n.title()


def parse(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    store = next((ln for ln in lines[:4] if re.search(r"[A-Za-z]{3,}", ln) and not re.search(r"\d{3}", ln)), "Unknown store")
    items, total = [], None
    for ln in lines:
        if SKIP.search(ln):
            m = re.search(PRICE + r"\s*$", ln)
            if m and re.search(r"\btotal\b", ln, re.I) and not re.search(r"sub", ln, re.I):
                total = _num(m.group(0))
            continue
        m = LINE.match(ln)
        if not m:
            continue
        price = _num(m.group("price"))
        if price <= 0:
            continue
        qty = float(m.group("qty")) if m.group("qty") else 1.0
        each = _num(m.group("each")) if m.group("each") else price / qty
        name = clean_name(m.group("name"))
        if len(name) < 3:
            continue
        items.append({"raw": ln, "name": name, "qty": qty, "unit_price": round(each, 4), "total": price, "category": category(name)})
    return {"store": store.title()[:40], "date": parse_date(text), "items": items, "total": total,
            "items_total": round(sum(i["total"] for i in items), 2)}


def match_names(new: list[str], known: list[str], cutoff: float = 0.84) -> dict[str, str]:
    """Map OCR'd names onto names already in the basket, so 'Whle Milk' joins 'Whole Milk'."""
    out = {}
    for n in new:
        if n in known:
            out[n] = n
            continue
        hit = difflib.get_close_matches(n, known, n=1, cutoff=cutoff)
        out[n] = hit[0] if hit else n
    return out


def today() -> date:
    return datetime.now().date()

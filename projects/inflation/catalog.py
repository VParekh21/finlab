"""Item → CPI category mapping, and the BLS series each category is compared against."""
from __future__ import annotations

import re

HEADLINE = {"CPI-U, all items": "CUUR0000SA0", "CPI-U, food at home": "CUUR0000SAF11"}

# category: (BLS series id, keywords). Order matters: first match wins.
CATEGORIES: dict[str, tuple[str, list[str]]] = {
    "Meat, poultry, fish & eggs": ("CUUR0000SAF112", ["egg", "chicken", "beef", "pork", "bacon", "sausage", "salmon", "tuna", "fish",
                                                     "turkey", "ham", "steak", "shrimp", "mince", "lamb", "mutton"]),
    "Dairy": ("CUUR0000SEFJ", ["milk", "cheese", "yogurt", "yoghurt", "butter", "cream", "paneer", "curd", "ghee"]),
    "Cereals & bakery": ("CUUR0000SAF111", ["bread", "bagel", "cereal", "oat", "rice", "pasta", "spaghetti", "flour", "atta", "tortilla",
                                            "muffin", "croissant", "bun", "granola", "noodle", "cracker"]),
    "Fruits & vegetables": ("CUUR0000SAF113", ["apple", "banana", "orange", "grape", "berr", "tomato", "potato", "onion", "lettuce",
                                               "spinach", "avocado", "lemon", "carrot", "broccoli", "mango", "pepper", "cucumber", "garlic", "salad"]),
    "Beverages": ("CUUR0000SAF114", ["coffee", "tea", "juice", "soda", "cola", "water", "drink", "kombucha"]),
    "Other food at home": ("CUUR0000SAF115", ["sugar", "oil", "sauce", "snack", "chips", "cookie", "biscuit", "chocolate", "peanut", "jam",
                                              "honey", "salt", "spice", "ketchup", "soup", "pesto", "hummus", "salsa", "mayo", "nut"]),
}
OTHER = "Other / non-food"

SKIP = re.compile(r"\b(sub\s*-?total|total|tax|vat|gst|change|cash|visa|mastercard|amex|debit|credit|balance|tender|"
                  r"savings|discount|coupon|points|thank|card\s*#|auth|approval|items?\s+sold|tip)\b", re.I)


def category(name: str) -> str:
    n = name.lower()
    for cat, (_, kws) in CATEGORIES.items():
        if any(k in n for k in kws):
            return cat
    return OTHER


def series_for(cat: str) -> str | None:
    return CATEGORIES[cat][0] if cat in CATEGORIES else None


def all_series() -> dict[str, str]:
    out = dict(HEADLINE)
    out.update({c: s for c, (s, _) in CATEGORIES.items()})
    return out

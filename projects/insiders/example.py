"""Invented Form 4 trades, so the radar can be tried without SEC access. Every company and person here is made up."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .data import COLS

COMPANIES = [("EXA", "Example Aerospace"), ("EXB", "Example Biotech"), ("EXC", "Example Cloud"), ("EXD", "Example Dairy"),
             ("EXE", "Example Energy"), ("EXF", "Example Freight"), ("EXG", "Example Games"), ("EXH", "Example Homes")]
ROLES = ["Chief Executive Officer", "Chief Financial Officer", "Director", "Chief Operating Officer", "Director"]


def trades(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    today = date.today()
    rows: list[dict] = []

    def add(i: int, who: int, day: date, code: str, value: float, price: float) -> None:
        ticker, name = COMPANIES[i]
        role = ROLES[who % len(ROLES)]
        rows.append({
            "accession": f"EXAMPLE-{len(rows):04d}", "filing_date": day + timedelta(days=1), "trade_date": day,
            "issuer_cik": 9_000_000 + i, "issuer_name": f"{name} (made up)", "ticker": ticker,
            "owner_cik": 8_000_000 + i * 10 + who, "owner_name": f"Insider {chr(65 + who)} of {ticker}",
            "relationship": "Director" if role == "Director" else "Officer", "title": role,
            "is_officer": role != "Director", "is_director": role == "Director", "is_ten_pct": False, "code": code,
            "shares": round(value / price), "price": round(price, 2), "acq_disp": "A" if code == "P" else "D",
            "owned_after": round(value / price * float(rng.uniform(3, 12))), "direct": "D", "source": "example",
        })

    for i in range(len(COMPANIES)):
        price = float(rng.uniform(12, 90))
        # Half the companies have a cluster: three or four insiders buying within a few days of each other.
        if i % 2 == 0:
            start = today - timedelta(days=int(rng.integers(4, 12) if i < 4 else rng.integers(40, 150)))
            for who in range(3 + int(i % 4 == 0)):
                add(i, who, start + timedelta(days=who), "P", float(rng.uniform(40_000, 600_000)), price)
        for _ in range(int(rng.integers(4, 10))):
            day = today - timedelta(days=int(rng.integers(5, 180)))
            add(i, int(rng.integers(0, 5)), day, "S" if rng.random() < 0.75 else "P", float(rng.uniform(10_000, 250_000)), price * float(rng.uniform(0.85, 1.15)))
    return pd.DataFrame(rows)[COLS]

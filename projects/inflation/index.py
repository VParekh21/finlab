"""Your personal price index, built like a statistics agency would (simplified).

1. Unit price per item per month (median of that month's purchases), carried forward when not bought.
2. Weights = each item's share of your total spending (what you actually buy, not the CPI basket).
3. Month-to-month, a weighted geometric mean of the price changes of items seen both months
   (chained Törnqvist-style), so items can enter and leave the basket.
4. Year-over-year rate = index now / index 12 months ago − 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_prices(items: pd.DataFrame) -> pd.DataFrame:
    df = items.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    p = df.groupby(["month", "name"])["unit_price"].median().unstack()
    full = pd.date_range(p.index.min(), p.index.max(), freq="MS")
    return p.reindex(full).ffill()


def weights(items: pd.DataFrame) -> pd.Series:
    s = items.groupby("name")["total"].sum()
    return s / s.sum()


def chained_index(prices: pd.DataFrame, w: pd.Series) -> pd.Series:
    idx = [100.0]
    for t in range(1, len(prices)):
        prev, cur = prices.iloc[t - 1], prices.iloc[t]
        ok = prev.notna() & cur.notna()
        if not ok.any():
            idx.append(idx[-1])
            continue
        ww = w.reindex(prices.columns[ok]).fillna(0)
        if ww.sum() == 0:
            idx.append(idx[-1])
            continue
        rel = np.log(cur[ok] / prev[ok])
        idx.append(idx[-1] * float(np.exp((ww * rel).sum() / ww.sum())))
    return pd.Series(idx, index=prices.index, name="personal")


def yoy(s: pd.Series) -> pd.Series:
    return s / s.shift(12) - 1


def annualized(s: pd.Series) -> float | None:
    s = s.dropna()
    if len(s) < 4:
        return None
    months = (s.index[-1].year - s.index[0].year) * 12 + s.index[-1].month - s.index[0].month
    return float((s.iloc[-1] / s.iloc[0]) ** (12 / months) - 1) if months > 0 else None


def item_table(items: pd.DataFrame) -> pd.DataFrame:
    """Per item: first/last price, annualized trend (log-linear fit), spend share, contribution."""
    w = weights(items)
    rows = []
    for name, g in items.groupby("name"):
        g = g.sort_values("date")
        t = (pd.to_datetime(g["date"]) - pd.to_datetime(g["date"]).min()).dt.days.to_numpy() / 365.25
        y = np.log(g["unit_price"].to_numpy())
        trend = None
        if len(g) >= 3 and t.max() >= 0.25:
            slope = np.polyfit(t, y, 1)[0]
            trend = float(np.exp(slope) - 1)
        rows.append({"item": name, "category": g["category"].iloc[0], "purchases": len(g), "first price": g["unit_price"].iloc[0],
                     "latest price": g["unit_price"].iloc[-1], "annual trend": trend, "spend share": float(w.get(name, 0)),
                     "contribution": (trend or 0) * float(w.get(name, 0))})
    return pd.DataFrame(rows).sort_values("contribution", ascending=False)


def by_category(items: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for cat, g in items.groupby("category"):
        if g["name"].nunique() == 0:
            continue
        p = monthly_prices(g)
        out[cat] = chained_index(p, weights(g))
    return out

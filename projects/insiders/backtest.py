"""Did clusters beat the market? Returns from the day after the last Form 4 was filed (no look-ahead), vs SPY."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from core import market

HORIZONS = {"1 month": 21, "3 months": 63}


def run(clusters: pd.DataFrame, max_names: int = 150) -> pd.DataFrame:
    c = clusters[(clusters["ticker"].str.len() > 0) & (pd.to_datetime(clusters["signal_date"]) < pd.Timestamp(date.today() - timedelta(days=35)))]
    c = c.sort_values("score", ascending=False).head(max_names).copy()
    if c.empty:
        return c
    start = pd.to_datetime(c["signal_date"]).min() - pd.Timedelta(days=10)
    tick = [t.replace(".", "-") for t in c["ticker"].unique()] + ["SPY"]
    px = market.closes(tick, start)
    if px.empty:
        return pd.DataFrame()
    for name, n in HORIZONS.items():
        rets, ex = [], []
        for r in c.itertuples():
            t = r.ticker.replace(".", "-")
            if t not in px:
                rets.append(np.nan)
                ex.append(np.nan)
                continue
            a = market.forward_return(px[t], r.signal_date, n)
            s = market.forward_return(px["SPY"], r.signal_date, n)
            rets.append(a if a is not None else np.nan)
            ex.append(a - s if a is not None and s is not None else np.nan)
        c[f"ret {name}"] = rets
        c[f"excess {name}"] = ex
    return c


def summary(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in HORIZONS:
        x = bt[f"excess {name}"].dropna()
        if len(x) == 0:
            continue
        se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        rows.append({"horizon": name, "n": len(x), "mean excess": x.mean(), "median excess": x.median(),
                     "beat SPY": (x > 0).mean(), "t-stat": x.mean() / se if se and se > 0 else np.nan})
    return pd.DataFrame(rows)

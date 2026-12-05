"""Cluster buys: several different insiders at one company buying on the open market within a short window.

One insider buying can mean anything. Three or more buying with their own money in the same couple of weeks
is one of the better-documented insider signals in the academic literature, so that's the alert.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

C_SUITE = ("ceo", "chief executive", "cfo", "chief financial", "president", "chair", "coo", "chief operating")


@dataclass
class Params:
    window_days: int = 14      # max gap between consecutive buys in one cluster
    min_insiders: int = 3
    min_value: float = 25_000  # ignore token purchases below this (per insider, summed)
    include_ten_pct: bool = False  # 10% holders are often funds, not insiders with inside knowledge


def purchases(trades: pd.DataFrame, p: Params) -> pd.DataFrame:
    b = trades[(trades["code"] == "P") & (trades["acq_disp"].fillna("A") == "A") & (trades["price"] > 0) & (trades["shares"] > 0)].copy()
    if not p.include_ten_pct:
        b = b[~(b["is_ten_pct"] & ~b["is_officer"] & ~b["is_director"])]
    b["value"] = b["shares"] * b["price"]
    b["trade_date"] = pd.to_datetime(b["trade_date"])
    b["filing_date"] = pd.to_datetime(b["filing_date"])
    return b


def find(trades: pd.DataFrame, p: Params = Params()) -> pd.DataFrame:
    b = purchases(trades, p)
    if b.empty:
        return pd.DataFrame()
    out = []
    for issuer, g in b.sort_values("trade_date").groupby("issuer_cik"):
        g = g.reset_index(drop=True)
        gap = g["trade_date"].diff().dt.days.fillna(0)
        chain = (gap > p.window_days).cumsum()
        for _, c in g.groupby(chain):
            per = c.groupby(["owner_cik", "owner_name"]).agg(value=("value", "sum"), title=("title", "first"), rel=("relationship", "first"),
                                                            officer=("is_officer", "max"), shares=("shares", "sum"),
                                                            after=("owned_after", "max")).reset_index()
            per = per[per["value"] >= p.min_value]
            if len(per) < p.min_insiders:
                continue
            csuite = per["title"].fillna("").str.lower().apply(lambda t: any(k in t for k in C_SUITE))
            total = float(per["value"].sum())
            stake_up = float(np.nanmedian((per["shares"] / per["after"].replace(0, np.nan)).to_numpy())) if per["after"].notna().any() else 0.0
            score = (min(48, 12 * len(per)) + (15 if csuite.any() else 0) + max(0, min(25, (math.log10(max(total, 1)) - 4) * 8))
                     + (7 if per["officer"].mean() >= 0.5 else 0) + (5 if stake_up > 0.10 else 0))
            out.append({
                "issuer_cik": issuer, "issuer": c["issuer_name"].iloc[-1], "ticker": c["ticker"].iloc[-1] or "",
                "start": c["trade_date"].min().date(), "end": c["trade_date"].max().date(), "signal_date": c["filing_date"].max().date(),
                "insiders": len(per), "c_suite": bool(csuite.any()), "total_value": total, "avg_price": float((c["value"].sum()) / c["shares"].sum()),
                "median_stake_increase": stake_up, "score": round(min(100.0, score), 1),
                "who": "; ".join(f"{r.owner_name} ({(r.title or r.rel or '').strip()[:28]}) ${r.value:,.0f}" for r in per.sort_values("value", ascending=False).itertuples()),
                "key": f"{issuer}-{c['trade_date'].min().date()}",
            })
    df = pd.DataFrame(out)
    return df.sort_values(["signal_date", "score"], ascending=False).reset_index(drop=True) if not df.empty else df

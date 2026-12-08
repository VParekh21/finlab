"""Saved calls, the stock's reaction, and the question that matters: does stress predict the next move?"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import text

from core import db, market

def E():
    return db.visitor_engine("stress", url_env="STRESS_DATABASE_URL")


def reaction(ticker: str, call_date: date, timing: str) -> dict:
    """timing: 'after close' → reaction is the next session; 'before open' / 'during market' → same session."""
    px = market.closes([ticker, "SPY"], call_date - timedelta(days=12), call_date + timedelta(days=14))
    if px.empty or ticker not in px:
        return {}
    px = px.dropna()
    d = pd.Timestamp(call_date)
    before = px[px.index < d] if timing != "after close" else px[px.index <= d]
    after = px[px.index >= d] if timing != "after close" else px[px.index > d]
    if before.empty or after.empty:
        return {}
    b = before.iloc[-1]

    def ret(n):
        if len(after) < n:
            return None, None
        a = after.iloc[n - 1]
        r = a[ticker] / b[ticker] - 1
        return float(r), float(r - (a["SPY"] / b["SPY"] - 1))

    r1, x1 = ret(1)
    r5, x5 = ret(5)
    return {"ret1": r1, "ex1": x1, "ret5": r5, "ex5": x5, "reaction_day": str(after.index[0].date())}


def save(row: dict) -> None:
    with E().begin() as c:
        c.execute(text("""CREATE TABLE IF NOT EXISTS calls (created TEXT, title TEXT, ticker TEXT, call_date TEXT, timing TEXT,
                          stress REAL, stress_prepared REAL, stress_qa REAL, ret1 REAL, ex1 REAL, ret5 REAL, ex5 REAL, minutes REAL, mode TEXT, detail TEXT)"""))
        c.execute(text("""INSERT INTO calls VALUES (:created, :title, :ticker, :call_date, :timing, :stress, :stress_prepared, :stress_qa,
                          :ret1, :ex1, :ret5, :ex5, :minutes, :mode, :detail)"""),
                  {"created": datetime.now().isoformat(timespec="seconds"), **{k: row.get(k) for k in
                   ["title", "ticker", "call_date", "timing", "stress", "stress_prepared", "stress_qa", "ret1", "ex1", "ret5", "ex5", "minutes", "mode"]},
                   "detail": json.dumps({k: v for k, v in row.items() if isinstance(v, (int, float, str, bool, type(None)))})})


def calls() -> pd.DataFrame:
    try:
        return pd.read_sql("SELECT * FROM calls ORDER BY call_date", E())
    except Exception:
        return pd.DataFrame()


def correlation(df: pd.DataFrame, col: str = "ex1") -> dict:
    d = df.dropna(subset=["stress", col])
    if len(d) < 3:
        return {"n": len(d)}
    s = stats.spearmanr(d["stress"], d[col])
    p = stats.pearsonr(d["stress"], d[col])
    hi = d[d["stress"] >= d["stress"].median()][col].mean()
    lo = d[d["stress"] < d["stress"].median()][col].mean()
    return {"n": len(d), "spearman": float(s.statistic), "spearman_p": float(s.pvalue), "pearson": float(p.statistic),
            "pearson_p": float(p.pvalue), "high_stress_mean": float(hi), "low_stress_mean": float(lo)}

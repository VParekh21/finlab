"""New-cluster alerts: shown in the app, and posted to a Discord/Slack webhook if ALERT_WEBHOOK_URL is set."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests
from sqlalchemy import text

from core.config import env

from .data import E


def _ensure():
    with E.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS insider_alerts (key TEXT PRIMARY KEY, sent_at TEXT, ticker TEXT, score REAL)"))


def fresh(clusters: pd.DataFrame, days: int = 10, min_score: float = 50) -> pd.DataFrame:
    if clusters.empty:
        return clusters
    return clusters[(pd.to_datetime(clusters["signal_date"]) >= pd.Timestamp(date.today() - timedelta(days=days))) & (clusters["score"] >= min_score)]


def unsent(clusters: pd.DataFrame) -> pd.DataFrame:
    _ensure()
    with E.connect() as c:
        sent = {r[0] for r in c.execute(text("SELECT key FROM insider_alerts"))}
    return clusters[~clusters["key"].isin(sent)]


def message(r) -> str:
    return (f"🟢 Insider cluster buy: {r.ticker or r.issuer} — {r.insiders} insiders bought ${r.total_value:,.0f} "
            f"between {r.start} and {r.end} (score {r.score:.0f}/100). {r.who[:300]}")


def send(clusters: pd.DataFrame) -> int:
    """Post each unsent cluster to the webhook (if configured) and mark it sent."""
    _ensure()
    url = env("ALERT_WEBHOOK_URL")
    n = 0
    for r in clusters.itertuples():
        if url:
            msg = message(r)
            requests.post(url, json={"content": msg, "text": msg}, timeout=15).raise_for_status()
        with E.begin() as c:
            c.execute(text("INSERT INTO insider_alerts (key, sent_at, ticker, score) VALUES (:k, :t, :tk, :s)"),
                      {"k": r.key, "t": date.today().isoformat(), "tk": r.ticker, "s": float(r.score)})
        n += 1
    return n

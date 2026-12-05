"""Market data via yfinance, cached on disk."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import yfinance as yf

from .cache import DAY, cached_obj


def history(ticker: str, start: str | date, end: str | date | None = None) -> pd.DataFrame:
    s = pd.Timestamp(start).date()
    en = pd.Timestamp(end).date() if end else date.today() + timedelta(days=1)
    key = f"{ticker}-{s}-{en}"
    ttl = 30 * DAY if en < date.today() - timedelta(days=3) else 0.25 * DAY

    def load():
        df = yf.download(ticker, start=str(s), end=str(en), progress=False, auto_adjust=True, threads=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df

    return cached_obj("yf-hist", key, ttl, load)


def closes(tickers: list[str], start: str | date, end: str | date | None = None) -> pd.DataFrame:
    tickers = sorted(set(tickers))
    s = pd.Timestamp(start).date()
    en = pd.Timestamp(end).date() if end else date.today() + timedelta(days=1)
    key = f"{','.join(tickers)}-{s}-{en}"
    ttl = 30 * DAY if en < date.today() - timedelta(days=3) else 0.25 * DAY

    def load():
        df = yf.download(tickers, start=str(s), end=str(en), progress=False, auto_adjust=True, threads=True)
        if df.empty:
            return pd.DataFrame()
        c = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": tickers[0]})
        return c

    return cached_obj("yf-close", key, ttl, load)


def info(ticker: str) -> dict:
    def load():
        try:
            i = yf.Ticker(ticker).info or {}
        except Exception:
            i = {}
        keep = ["shortName", "longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE", "priceToBook",
                "currentPrice", "regularMarketPrice", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "dividendYield", "beta",
                "recommendationKey", "targetMeanPrice", "sharesOutstanding", "enterpriseToEbitda", "pegRatio",
                "longBusinessSummary", "currency"]
        return {k: i.get(k) for k in keep}

    return cached_obj("yf-info", ticker, 0.5 * DAY, load)


def forward_return(px: pd.Series, when: datetime | date | str, days: int) -> float | None:
    """Return from the first close strictly after `when` to `days` trading days later."""
    px = px.dropna()
    if px.empty:
        return None
    t = pd.Timestamp(when)
    after = px[px.index > t]
    if len(after) <= days:
        return None
    base = px[px.index <= t]
    if base.empty:
        return None
    return float(after.iloc[days - 1] / base.iloc[-1] - 1) if days > 0 else None

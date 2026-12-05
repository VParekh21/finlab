"""SEC EDGAR client: ticker → CIK, XBRL company facts, filing lists, filing text, bulk files.

Follows SEC's fair-access rules: a descriptive User-Agent and at most ~8 requests a second.
"""
from __future__ import annotations

import re
import threading
import time

import requests
from bs4 import BeautifulSoup

from .cache import DAY, cached_bytes, cached_json
from .config import SEC_USER_AGENT

_session = requests.Session()
_session.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_lock = threading.Lock()
_last = [0.0]
MIN_GAP = 0.125  # 8 req/s, under SEC's 10/s ceiling


class SecError(RuntimeError):
    pass


def get(url: str, timeout: float = 30) -> requests.Response:
    with _lock:
        wait = MIN_GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
    for attempt in range(3):
        r = _session.get(url, timeout=timeout)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 403:
            raise SecError("SEC refused the request (403). Set SEC_USER_AGENT in .env to 'Your Name your@email.com'.")
        if r.status_code == 404:
            raise SecError(f"Not found on EDGAR: {url}")
        r.raise_for_status()
        return r
    raise SecError(f"EDGAR kept failing for {url}")


def ticker_map() -> dict[str, dict]:
    data = cached_json("sec", "company_tickers", 7 * DAY, lambda: get("https://www.sec.gov/files/company_tickers.json").json())
    return {v["ticker"].upper(): {"cik": int(v["cik_str"]), "name": v["title"]} for v in data.values()}


# Verified against data.sec.gov submissions on 2026-12-05. Used when www.sec.gov refuses the
# User-Agent (it needs a real contact address), so the popular names still work out of the box.
FALLBACK = {'AAPL': 320193, 'MSFT': 789019, 'NVDA': 1045810, 'AMZN': 1018724, 'GOOGL': 1652044, 'META': 1326801, 'TSLA': 1318605,
            'COST': 909832, 'JPM': 19617, 'KO': 21344, 'NFLX': 1065280, 'AMD': 2488, 'INTC': 50863, 'WMT': 104169, 'DIS': 1744489,
            'NKE': 320187, 'PEP': 77476, 'V': 1403161, 'MA': 1141391, 'JNJ': 200406, 'PG': 80424, 'UNH': 731766, 'HD': 354950,
            'ORCL': 1341439, 'CRM': 1108524, 'ADBE': 796343, 'PYPL': 1633917, 'UBER': 1543151, 'SBUX': 829224, 'MCD': 63908,
            'BA': 12927, 'CSCO': 858877, 'AVGO': 1730168, 'PLTR': 1321655, 'CMG': 1058090, 'LULU': 1397187, 'ABNB': 1559720,
            'SNOW': 1640147, 'CRWD': 1535527}


def www_ok() -> bool:
    """Whether www.sec.gov (filings, bulk data, ticker list) accepts our User-Agent."""
    try:
        ticker_map()
        return True
    except SecError:
        return False


def lookup(ticker: str) -> dict:
    t = ticker.strip().upper().replace(".", "-")
    try:
        m = ticker_map()
    except SecError:
        if t in FALLBACK:
            cik = FALLBACK[t]
            return {"ticker": t, "cik": cik, "name": submissions(cik).get("name", t)}
        raise SecError(f"{t} needs the full SEC ticker list, which needs SEC_USER_AGENT set in .env "
                       f"(built-in tickers: {', '.join(sorted(FALLBACK))}).")
    if t not in m:
        raise SecError(f"{ticker} isn't a ticker SEC knows. EDGAR covers US-listed companies (try AAPL, NVDA, COST).")
    return {"ticker": t, **m[t]}


def cik10(cik: int) -> str:
    return f"{int(cik):010d}"


def company_facts(cik: int) -> dict:
    return cached_json("sec", f"facts-{cik}", 1 * DAY, lambda: get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10(cik)}.json").json())


def submissions(cik: int) -> dict:
    return cached_json("sec", f"subs-{cik}", 0.5 * DAY, lambda: get(f"https://data.sec.gov/submissions/CIK{cik10(cik)}.json").json())


def filings(cik: int, forms: tuple[str, ...] = ("10-K",)) -> list[dict]:
    rec = submissions(cik)["filings"]["recent"]
    out = []
    for i, form in enumerate(rec["form"]):
        if form in forms:
            acc = rec["accessionNumber"][i]
            doc = rec["primaryDocument"][i]
            out.append({
                "form": form, "accession": acc, "filed": rec["filingDate"][i], "period": rec["reportDate"][i],
                "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}",
                "index": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/",
            })
    return out


def filing_text(url: str) -> str:
    raw = cached_bytes("sec-doc", url, 30 * DAY, lambda: get(url, timeout=60).content)
    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\xa0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


_ITEM = r"\n\s*item\s*{n}\s*[\.:\-—–]?\s*"


def section(text: str, start: str, end: str) -> str:
    """The longest match between 'Item <start>' and 'Item <end>' (skips the table of contents hit)."""
    pat = re.compile(_ITEM.format(n=re.escape(start)) + r"(.*?)" + _ITEM.format(n=re.escape(end)), re.I | re.S)
    best = ""
    for m in pat.finditer("\n" + text):
        if len(m.group(1)) > len(best):
            best = m.group(1)
    return best.strip()


def bulk(url: str, ttl: float = 30 * DAY) -> bytes:
    return cached_bytes("sec-bulk", url, ttl, lambda: get(url, timeout=180).content)

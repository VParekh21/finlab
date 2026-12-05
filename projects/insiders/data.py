"""Getting Form 4 insider trades out of EDGAR.

Two sources:
- bulk: SEC's quarterly "Insider Transactions Data Sets" (every Form 3/4/5, tab-separated, one zip per quarter);
  good for history and the backtest.
- live: the EDGAR daily index for the last few days, reading each Form 4's XML; good for alerts.
Only open-market purchases (code P) and sales (code S) are kept.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date, timedelta
from typing import Callable
from xml.etree import ElementTree as ET

import pandas as pd
from sqlalchemy import text

from core import db, sec

E = db.engine("insiders")
TABLE = "insider_trades"
COLS = ["accession", "filing_date", "trade_date", "issuer_cik", "issuer_name", "ticker", "owner_cik", "owner_name", "relationship",
        "title", "is_officer", "is_director", "is_ten_pct", "code", "shares", "price", "acq_disp", "owned_after", "direct", "source"]


def quarters(n: int = 12) -> list[str]:
    """Most recent quarters SEC has likely published (a quarter appears a few weeks after it ends)."""
    t = date.today() - timedelta(days=25)
    q = (t.month - 1) // 3  # current quarter index 0-3; the finished one is q-1
    y = t.year
    out = []
    for _ in range(n):
        q -= 1
        if q < 0:
            q, y = 3, y - 1
        out.append(f"{y}q{q + 1}")
    return out


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce").dt.date


def load_quarter(q: str) -> pd.DataFrame:
    raw = sec.bulk(f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip", ttl=365 * 86400)
    z = zipfile.ZipFile(io.BytesIO(raw))

    def read(name):
        member = next(m for m in z.namelist() if m.upper().endswith(name))
        return pd.read_csv(z.open(member), sep="\t", dtype=str, low_memory=False, on_bad_lines="skip")

    sub, own, nd = read("SUBMISSION.TSV"), read("REPORTINGOWNER.TSV"), read("NONDERIV_TRANS.TSV")
    for df in (sub, own, nd):
        df.columns = [c.upper() for c in df.columns]
    nd = nd[nd["TRANS_CODE"].isin(["P", "S"])]
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
    m = nd.merge(sub[["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"]], on="ACCESSION_NUMBER")
    # one owner per accession (joint filings repeat the trade; keep the first owner listed)
    own = own.drop_duplicates("ACCESSION_NUMBER")
    m = m.merge(own[["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]], on="ACCESSION_NUMBER", how="left")
    rel = m["RPTOWNER_RELATIONSHIP"].fillna("")
    out = pd.DataFrame({
        "accession": m["ACCESSION_NUMBER"], "filing_date": _date(m["FILING_DATE"]), "trade_date": _date(m["TRANS_DATE"]),
        "issuer_cik": pd.to_numeric(m["ISSUERCIK"], errors="coerce"), "issuer_name": m["ISSUERNAME"],
        "ticker": m["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip(),
        "owner_cik": pd.to_numeric(m["RPTOWNERCIK"], errors="coerce"), "owner_name": m["RPTOWNERNAME"], "relationship": rel,
        "title": m["RPTOWNER_TITLE"].fillna(""), "is_officer": rel.str.contains("Officer", case=False),
        "is_director": rel.str.contains("Director", case=False), "is_ten_pct": rel.str.contains("TenPercent|10%", case=False, regex=True),
        "code": m["TRANS_CODE"], "shares": pd.to_numeric(m["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(m["TRANS_PRICEPERSHARE"], errors="coerce"), "acq_disp": m["TRANS_ACQUIRED_DISP_CD"],
        "owned_after": pd.to_numeric(m.get("SHRS_OWND_FOLWNG_TRANS"), errors="coerce"),
        "direct": m.get("DIRECT_INDIRECT_OWNERSHIP", pd.Series("", index=m.index)), "source": f"bulk {q}",
    })
    return out.dropna(subset=["trade_date", "shares"])


# ------------------------------------------------------------------ live (daily index + XML)

def _v(node, path: str) -> str:
    x = node.find(path)
    if x is None:
        return ""
    v = x.find("value")
    return ((v.text if v is not None else x.text) or "").strip()


def parse_form4(xml: str, accession: str, filed: date) -> list[dict]:
    root = ET.fromstring(xml)
    issuer = root.find("issuer")
    owner = root.find("reportingOwner")
    if issuer is None or owner is None:
        return []
    r = owner.find("reportingOwnerRelationship")
    flags = {k: (_v(r, k) if r is not None else "").lower() in ("1", "true") for k in ("isDirector", "isOfficer", "isTenPercentOwner")}
    rel = ", ".join(n for n, k in (("Director", "isDirector"), ("Officer", "isOfficer"), ("TenPercentOwner", "isTenPercentOwner")) if flags[k])
    base = {"accession": accession, "filing_date": filed, "issuer_cik": int(_v(issuer, "issuerCik") or 0), "issuer_name": _v(issuer, "issuerName"),
            "ticker": _v(issuer, "issuerTradingSymbol").upper(), "owner_cik": int(_v(owner, "reportingOwnerId/rptOwnerCik") or 0),
            "owner_name": _v(owner, "reportingOwnerId/rptOwnerName"), "relationship": rel,
            "title": _v(r, "officerTitle") if r is not None else "", "is_officer": flags["isOfficer"], "is_director": flags["isDirector"],
            "is_ten_pct": flags["isTenPercentOwner"], "source": "live"}
    rows = []
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _v(t, "transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        try:
            rows.append({**base, "trade_date": pd.Timestamp(_v(t, "transactionDate")).date(), "code": code,
                         "shares": float(_v(t, "transactionAmounts/transactionShares") or 0),
                         "price": float(_v(t, "transactionAmounts/transactionPricePerShare") or 0),
                         "acq_disp": _v(t, "transactionAmounts/transactionAcquiredDisposedCode"),
                         "owned_after": float(_v(t, "postTransactionAmounts/sharesOwnedFollowingTransaction") or 0),
                         "direct": _v(t, "ownershipNature/directOrIndirectOwnership")})
        except ValueError:
            continue
    return rows


def daily_form4_index(d: date) -> list[tuple[str, str]]:
    q = (d.month - 1) // 3 + 1
    url = f"https://www.sec.gov/Archives/edgar/daily-index/{d.year}/QTR{q}/form.{d:%Y%m%d}.idx"
    try:
        body = sec.bulk(url, ttl=30 * 86400 if d < date.today() else 3600).decode("latin-1")
    except sec.SecError:
        return []  # weekend / holiday
    seen, out = set(), []
    for ln in body.splitlines():
        if not (ln.startswith("4 ") or ln.startswith("4/A ")):
            continue
        path = ln.split()[-1]
        if path.endswith(".txt") and path not in seen:
            seen.add(path)
            out.append((path, re.search(r"(\d{10}-\d{2}-\d{6})", path).group(1)))
    return out


def load_live(days: int = 2, progress: Callable[[float, str], None] | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    dates = [date.today() - timedelta(days=i) for i in range(days + 3)][: days + 3]
    todo: list[tuple[date, str, str]] = []
    for d in dates:
        todo += [(d, p, a) for p, a in daily_form4_index(d)]
        if len({x[0] for x in todo}) >= days:
            break
    for i, (d, path, acc) in enumerate(todo):
        try:
            txt = sec.bulk("https://www.sec.gov/Archives/" + path, ttl=365 * 86400).decode("utf-8", "ignore")
            m = re.search(r"<XML>(.*?)</XML>", txt, re.S)
            if m:
                rows += parse_form4(m.group(1).strip(), acc, d)
        except Exception:
            pass
        if progress and i % 10 == 0:
            progress((i + 1) / len(todo), f"Form 4 {i + 1}/{len(todo)} · {d}")
    return pd.DataFrame(rows, columns=COLS)


# ------------------------------------------------------------------ storage

def save(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df[COLS].copy()
    accs = df["accession"].unique().tolist()
    with E.begin() as c:
        exists = E.dialect.has_table(c, TABLE)
        if exists:
            for i in range(0, len(accs), 500):
                chunk = accs[i:i + 500]
                c.execute(text(f"DELETE FROM {TABLE} WHERE accession IN ({','.join(':a' + str(j) for j in range(len(chunk)))})"),
                          {f"a{j}": a for j, a in enumerate(chunk)})
    df.to_sql(TABLE, E, if_exists="append", index=False, chunksize=5000)
    return len(df)


def trades() -> pd.DataFrame:
    try:
        df = pd.read_sql(f"SELECT * FROM {TABLE}", E)
    except Exception:
        return pd.DataFrame(columns=COLS)
    for c in ("trade_date", "filing_date"):
        df[c] = pd.to_datetime(df[c]).dt.date
    for c in ("is_officer", "is_director", "is_ten_pct"):
        df[c] = df[c].astype(bool)
    return df


def loaded_sources() -> list[str]:
    try:
        with E.connect() as c:
            return [r[0] for r in c.execute(text(f"SELECT DISTINCT source FROM {TABLE}"))]
    except Exception:
        return []

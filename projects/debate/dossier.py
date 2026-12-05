"""The evidence file both debaters argue from.

Numbers come from the company's own XBRL filings (SEC companyfacts), text from its latest 10-K
(Risk Factors + MD&A), and the price/valuation from Yahoo Finance. Every number gets an ID like
[F7] so the agents must cite it and the judge can check the citations are real.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

import pandas as pd

from core import market, sec

# Each concept tries several XBRL tags because companies report the same thing differently.
CONCEPTS: dict[str, list[str]] = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "debt": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "rnd": ["ResearchAndDevelopmentExpense"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
FLOW = {"revenue", "gross_profit", "operating_income", "net_income", "eps", "cfo", "capex", "rnd", "buybacks", "shares"}


@dataclass
class Fact:
    id: str
    label: str
    value: str
    source: str


@dataclass
class Dossier:
    ticker: str
    name: str
    cik: int
    sector: str = ""
    industry: str = ""
    summary: str = ""
    filing: dict = field(default_factory=dict)
    annual: dict = field(default_factory=dict)  # concept -> {fy: value}
    metrics: dict = field(default_factory=dict)
    facts: list[Fact] = field(default_factory=list)
    risk_text: str = ""
    mdna_text: str = ""
    price: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def fact_ids(self) -> set[str]:
        return {f.id for f in self.facts}

    def facts_block(self) -> str:
        return "\n".join(f"[{f.id}] {f.label}: {f.value}  (source: {f.source})" for f in self.facts)


def _annual_series(facts: dict, tags: list[str], flow: bool) -> dict[int, float]:
    """FY values from 10-K filings, latest restatement wins. Flow items must cover ~a year."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        node = gaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        vals = units.get("USD") or units.get("USD/shares") or units.get("shares") or next(iter(units.values()), [])
        out: dict[int, tuple[str, float]] = {}
        for v in vals:
            if v.get("form") not in ("10-K", "10-K/A") or v.get("fp") != "FY":
                continue
            end = v.get("end")
            if flow:
                start = v.get("start")
                if not start:
                    continue
                days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                if not 330 <= days <= 400:
                    continue
            fy = pd.Timestamp(end).year if pd.Timestamp(end).month > 3 else pd.Timestamp(end).year - 1
            filed = v.get("filed", "")
            if fy not in out or filed >= out[fy][0]:
                out[fy] = (filed, float(v["val"]))
        if len(out) >= 2:
            return {k: out[k][1] for k in sorted(out)[-5:]}
    return {}


def _g(series: dict[int, float]) -> float | None:
    ys = sorted(series)
    if len(ys) < 2 or not series[ys[-2]]:
        return None
    return series[ys[-1]] / abs(series[ys[-2]]) - 1


def _cagr(series: dict[int, float]) -> float | None:
    ys = sorted(series)
    if len(ys) < 3 or series[ys[0]] <= 0 or series[ys[-1]] <= 0:
        return None
    return (series[ys[-1]] / series[ys[0]]) ** (1 / (ys[-1] - ys[0])) - 1


def _latest(series: dict[int, float]):
    return series[max(series)] if series else None


def fmt_money(x: float | None) -> str:
    if x is None:
        return "n/a"
    a = abs(x)
    s = "-" if x < 0 else ""
    if a >= 1e9:
        return f"{s}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{s}${a / 1e6:,.1f}M"
    return f"{s}${a:,.0f}"


def fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def build(ticker: str, excerpt_chars: int = 14000) -> Dossier:
    co = sec.lookup(ticker)
    d = Dossier(ticker=co["ticker"], name=co["name"], cik=co["cik"])

    # 1. Financials from XBRL
    facts = sec.company_facts(co["cik"])
    for key, tags in CONCEPTS.items():
        s = _annual_series(facts, tags, key in FLOW)
        if s:
            d.annual[key] = s

    a = d.annual
    rev, ni, op, gp = a.get("revenue", {}), a.get("net_income", {}), a.get("operating_income", {}), a.get("gross_profit", {})
    cfo, capex = a.get("cfo", {}), a.get("capex", {})
    fy = max(rev) if rev else (max(ni) if ni else None)

    def margin(num: dict, y):
        return num[y] / rev[y] if y in num and y in rev and rev[y] else None

    prev = (sorted(rev)[-2] if len(rev) >= 2 else None)
    m = d.metrics
    m["fy"] = fy
    m["revenue"] = _latest(rev)
    m["rev_growth"] = _g(rev)
    m["rev_cagr"] = _cagr(rev)
    m["net_income"] = _latest(ni)
    m["ni_growth"] = _g(ni)
    m["gross_margin"] = margin(gp, fy)
    m["gross_margin_prev"] = margin(gp, prev)
    m["op_margin"] = margin(op, fy)
    m["op_margin_prev"] = margin(op, prev)
    m["net_margin"] = margin(ni, fy)
    fcf = {y: cfo[y] - capex.get(y, 0) for y in cfo}
    m["fcf"] = _latest(fcf)
    m["fcf_prev"] = fcf[sorted(fcf)[-2]] if len(fcf) >= 2 else None
    m["fcf_margin"] = (m["fcf"] / m["revenue"]) if m["fcf"] is not None and m["revenue"] else None
    m["cash"] = _latest(a.get("cash", {}))
    m["debt"] = _latest(a.get("debt", {}))
    m["equity"] = _latest(a.get("equity", {}))
    m["net_debt"] = (m["debt"] or 0) - (m["cash"] or 0) if (m["debt"] is not None or m["cash"] is not None) else None
    m["debt_to_equity"] = (m["debt"] / m["equity"]) if m["debt"] and m["equity"] and m["equity"] > 0 else None
    m["rnd_intensity"] = (_latest(a.get("rnd", {})) / m["revenue"]) if a.get("rnd") and m["revenue"] else None
    m["buybacks"] = _latest(a.get("buybacks", {}))
    sh = a.get("shares", {})
    m["share_change"] = _g(sh)

    # 2. Market data
    info = market.info(d.ticker)
    d.sector, d.industry = info.get("sector") or "", info.get("industry") or ""
    d.name = info.get("shortName") or re.sub(r"\s*/\w+/?$", "", d.name).title()
    d.summary = (info.get("longBusinessSummary") or "")[:900]
    hist = market.history(d.ticker, date.today() - timedelta(days=400))
    px = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)
    last = float(px.iloc[-1]) if len(px) else (info.get("currentPrice") or info.get("regularMarketPrice"))
    r1y = float(px.iloc[-1] / px[px.index >= px.index[-1] - pd.Timedelta(days=365)].iloc[0] - 1) if len(px) > 200 else None
    mcap = info.get("marketCap")
    d.price = {
        "last": last, "ret_1y": r1y, "market_cap": mcap,
        "pe": info.get("trailingPE"), "fwd_pe": info.get("forwardPE"), "ev_ebitda": info.get("enterpriseToEbitda"),
        "hi52": info.get("fiftyTwoWeekHigh"), "lo52": info.get("fiftyTwoWeekLow"), "beta": info.get("beta"),
        "target": info.get("targetMeanPrice"), "rating": info.get("recommendationKey"),
        "fcf_yield": (m["fcf"] / mcap) if m["fcf"] and mcap else None,
    }

    # 3. Latest 10-K text
    tenk = sec.filings(co["cik"], ("10-K",))
    if tenk:
        f = tenk[0]
        d.filing = f
        try:
            text = sec.filing_text(f["url"])
            risk = sec.section(text, "1A", "1B") or sec.section(text, "1A", "2")
            mdna = sec.section(text, "7", "7A") or sec.section(text, "7", "8")
            d.risk_text = risk[:excerpt_chars]
            d.mdna_text = mdna[:excerpt_chars]
            d.filing["risk_chars"], d.filing["mdna_chars"] = len(risk), len(mdna)
        except sec.SecError:
            pass

    # 4. Numbered facts
    src_x = f"10-K XBRL, FY{fy}" if fy else "10-K XBRL"
    src_p = "Yahoo Finance, " + date.today().isoformat()
    add = d.facts.append
    n = iter(range(1, 200))

    def fact(label, value, src):
        if value not in (None, "n/a"):
            add(Fact(f"F{next(n)}", label, value, src))

    fact("Revenue (latest fiscal year)", fmt_money(m["revenue"]), src_x)
    fact("Revenue growth, year on year", fmt_pct(m["rev_growth"]) if m["rev_growth"] is not None else None, src_x)
    fact(f"Revenue CAGR over {len(rev) - 1} years", fmt_pct(m["rev_cagr"]) if m["rev_cagr"] is not None else None, src_x)
    for y in sorted(rev):
        fact(f"Revenue FY{y}", fmt_money(rev[y]), f"10-K XBRL, FY{y}")
    fact("Net income (latest FY)", fmt_money(m["net_income"]), src_x)
    fact("Net income growth, year on year", fmt_pct(m["ni_growth"]) if m["ni_growth"] is not None else None, src_x)
    fact("Gross margin (latest FY)", fmt_pct(m["gross_margin"]).lstrip("+") if m["gross_margin"] is not None else None, src_x)
    fact("Gross margin (prior FY)", fmt_pct(m["gross_margin_prev"]).lstrip("+") if m["gross_margin_prev"] is not None else None, src_x)
    fact("Operating margin (latest FY)", fmt_pct(m["op_margin"]).lstrip("+") if m["op_margin"] is not None else None, src_x)
    fact("Operating margin (prior FY)", fmt_pct(m["op_margin_prev"]).lstrip("+") if m["op_margin_prev"] is not None else None, src_x)
    fact("Free cash flow (CFO − capex, latest FY)", fmt_money(m["fcf"]), src_x)
    fact("Free cash flow (prior FY)", fmt_money(m["fcf_prev"]), src_x)
    fact("Cash and equivalents", fmt_money(m["cash"]), src_x)
    fact("Long-term debt", fmt_money(m["debt"]), src_x)
    fact("Net debt (debt − cash; negative = net cash)", fmt_money(m["net_debt"]), src_x)
    fact("Debt / equity", f"{m['debt_to_equity']:.2f}x" if m["debt_to_equity"] is not None else None, src_x)
    fact("R&D as % of revenue", fmt_pct(m["rnd_intensity"]).lstrip("+") if m["rnd_intensity"] is not None else None, src_x)
    fact("Share buybacks (latest FY)", fmt_money(m["buybacks"]), src_x)
    fact("Diluted share count change, YoY", fmt_pct(m["share_change"]) if m["share_change"] is not None else None, src_x)
    p = d.price
    fact("Share price", f"${p['last']:,.2f}" if p["last"] else None, src_p)
    fact("Market cap", fmt_money(p["market_cap"]), src_p)
    fact("1-year price return", fmt_pct(p["ret_1y"]) if p["ret_1y"] is not None else None, src_p)
    fact("Trailing P/E", f"{p['pe']:.1f}x" if p["pe"] else None, src_p)
    fact("Forward P/E", f"{p['fwd_pe']:.1f}x" if p["fwd_pe"] else None, src_p)
    fact("EV / EBITDA", f"{p['ev_ebitda']:.1f}x" if p["ev_ebitda"] else None, src_p)
    fact("Free-cash-flow yield (FCF / market cap)", fmt_pct(p["fcf_yield"]).lstrip("+") if p["fcf_yield"] is not None else None, src_p + " + 10-K")
    fact("52-week range", f"${p['lo52']:,.2f} – ${p['hi52']:,.2f}" if p["lo52"] and p["hi52"] else None, src_p)
    fact("Beta", f"{p['beta']:.2f}" if p["beta"] else None, src_p)
    return d

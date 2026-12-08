"""Bull vs Bear: two agents argue a stock from its filings, a third judges.

Six turns (opening, rebuttal, closing for each side), then a judge returns structured scores.
With an Anthropic key the agents are Claude; without one, a rule-based engine argues from the
same numbered facts so the app still works end to end.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator

from sqlalchemy import text

from core import db, llm

from .dossier import Dossier

STAGES = [("bull", "opening"), ("bear", "opening"), ("bull", "rebuttal"), ("bear", "rebuttal"), ("bull", "closing"), ("bear", "closing")]

STAGE_BRIEF = {
    "opening": "Give your opening case: your 3 strongest arguments, each anchored in specific facts.",
    "rebuttal": "Rebut the opponent. Take their strongest point head on, show what it misses, and add one new piece of evidence.",
    "closing": "Close. Summarise why your side wins in one paragraph, and name the single number that matters most.",
}

RULES = """You are taking part in a structured equity debate about {name} ({ticker}).
Ground rules (the judge enforces them):
- Use only the evidence below. Cite numbers by their fact ID, like [F3]. Quote filing text in "double quotes" and tag it [10-K].
- Never invent a number. If something isn't in the evidence, say it's unknown.
- 170-240 words. Plain, confident prose; no headings, no bullet lists, no disclaimers.
- This is an educational exercise, not investment advice; don't add that sentence, the app shows it.

=== EVIDENCE: numbered facts ===
{facts}

=== Business summary (Yahoo Finance) ===
{summary}

=== 10-K Item 1A, Risk Factors (excerpt, filed {filed}) ===
{risk}

=== 10-K Item 7, MD&A (excerpt) ===
{mdna}
"""

ROLE = {
    "bull": "You are the BULL. Argue the stock is a buy at today's price: growth, quality, cash generation, moat, valuation upside.",
    "bear": "You are the BEAR. Argue the stock is a sell or avoid at today's price: valuation risk, slowing growth, margin pressure, balance sheet, the risks the company itself discloses.",
}

JUDGE_SYSTEM = """You are an impartial investment-committee chair judging a bull vs bear debate.
Judge argument quality, not your own view of the stock. Reward specific, correctly cited evidence and
direct rebuttal; penalise invented or uncited numbers, vagueness and ignoring the other side.
The evidence file the debaters had is below; check their citations against it.

{facts}
"""

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["winner", "confidence", "summary", "scores", "decisive_points", "unsupported_claims", "what_would_change_my_mind"],
    "properties": {
        "winner": {"type": "string", "enum": ["bull", "bear", "tie"]},
        "confidence": {"type": "integer", "description": "50-100"},
        "summary": {"type": "string"},
        "scores": {
            "type": "object", "additionalProperties": False, "required": ["bull", "bear"],
            "properties": {s: {
                "type": "object", "additionalProperties": False,
                "required": ["evidence", "reasoning", "rebuttal", "risk_awareness"],
                "properties": {k: {"type": "integer", "description": "1-10"} for k in ["evidence", "reasoning", "rebuttal", "risk_awareness"]},
            } for s in ("bull", "bear")},
        },
        "decisive_points": {"type": "array", "items": {"type": "string"}},
        "unsupported_claims": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["side", "claim"],
            "properties": {"side": {"type": "string", "enum": ["bull", "bear"]}, "claim": {"type": "string"}}}},
        "what_would_change_my_mind": {"type": "string"},
    },
}


@dataclass
class Turn:
    side: str
    stage: str
    text: str


@dataclass
class Debate:
    ticker: str
    mode: str  # "claude" | "offline"
    turns: list[Turn] = field(default_factory=list)
    verdict: dict = field(default_factory=dict)
    integrity: dict = field(default_factory=dict)

    def transcript(self) -> str:
        return "\n\n".join(f"{t.side.upper()} ({t.stage}):\n{t.text}" for t in self.turns)


# ---------------------------------------------------------------- Claude mode

def _context(d: Dossier) -> str:
    return RULES.format(
        name=d.name, ticker=d.ticker, facts=d.facts_block(), summary=d.summary or "n/a",
        filed=d.filing.get("filed", "n/a"), risk=d.risk_text or "(not found in filing)", mdna=d.mdna_text or "(not found in filing)",
    )


def claude_turn(d: Dossier, debate: Debate, side: str, stage: str) -> Iterator[str]:
    prompt = (f"{ROLE[side]}\n\nDebate so far:\n{debate.transcript() or '(you speak first)'}\n\n"
              f"Your turn: {stage.upper()}. {STAGE_BRIEF[stage]}")
    yield from llm.stream_text(_context(d), prompt, effort="medium", max_tokens=3000)


def claude_judge(d: Dossier, debate: Debate) -> dict:
    v = llm.json_call(JUDGE_SYSTEM.format(facts=d.facts_block()), "Full debate transcript:\n\n" + debate.transcript() +
                      "\n\nScore both sides 1-10 on each criterion and pick a winner.", JUDGE_SCHEMA, effort="high")
    v["confidence"] = max(50, min(100, int(v.get("confidence", 60))))
    return v


# ---------------------------------------------------------------- offline mode

def _fid(d: Dossier, label_start: str) -> str:
    for f in d.facts:
        if f.label.startswith(label_start):
            return f"[{f.id}]"
    return ""


def _signals(d: Dossier) -> dict[str, list[tuple[float, str]]]:
    m, p = d.metrics, d.price
    bull: list[tuple[float, str]] = []
    bear: list[tuple[float, str]] = []
    F = lambda s: _fid(d, s)  # noqa: E731

    g = m.get("rev_growth")
    if g is not None:
        if g > 0.08:
            bull.append((min(3, g * 15), f"Revenue grew {g * 100:.1f}% last year {F('Revenue growth')}, and over the full period the CAGR is {F('Revenue CAGR')}; this is a business still compounding, not one fighting for relevance."))
        elif g < 0.03:
            bear.append((min(3, (0.03 - g) * 30 + 1), f"Top-line growth has stalled at {g * 100:.1f}% {F('Revenue growth')}. A company that can't grow revenue has to keep cutting costs to grow earnings, and that runs out."))
    om, omp = m.get("op_margin"), m.get("op_margin_prev")
    if om is not None and omp is not None:
        if om > omp + 0.005:
            bull.append((1.5 + min(1.5, (om - omp) * 40), f"Operating margin expanded from {omp * 100:.1f}% {F('Operating margin (prior')} to {om * 100:.1f}% {F('Operating margin (latest')}. That's operating leverage: each new dollar of revenue is more profitable than the last."))
        elif om < omp - 0.005:
            bear.append((1.5 + min(1.5, (omp - om) * 40), f"Operating margin fell from {omp * 100:.1f}% {F('Operating margin (prior')} to {om * 100:.1f}% {F('Operating margin (latest')}. Margins compressing while the market prices in growth is exactly how multiples de-rate."))
    if om is not None and om > 0.25:
        bull.append((1.5, f"An operating margin of {om * 100:.1f}% {F('Operating margin (latest')} signals real pricing power; competitors can't easily undercut a business this profitable."))
    fcf, fcfp = m.get("fcf"), m.get("fcf_prev")
    if fcf is not None:
        if fcf > 0 and (fcfp is None or fcf >= fcfp):
            bull.append((2, f"Free cash flow is {F('Free cash flow (CFO')} and rising from {F('Free cash flow (prior')}; the earnings are backed by cash, which funds buybacks {F('Share buybacks')} without new debt."))
        elif fcf < 0:
            bear.append((2.5, f"Free cash flow is negative {F('Free cash flow (CFO')}: the business consumes cash, so growth has to be financed by debt or dilution."))
        elif fcfp and fcf < fcfp * 0.85:
            bear.append((1.5, f"Free cash flow dropped from {F('Free cash flow (prior')} to {F('Free cash flow (CFO')}; cash generation is moving the wrong way."))
    nd = m.get("net_debt")
    if nd is not None:
        if nd < 0:
            bull.append((1.5, f"The balance sheet is net cash {F('Net debt')}, so the company can invest through a downturn instead of defending its credit rating."))
        elif m.get("debt_to_equity") and m["debt_to_equity"] > 1.5:
            bear.append((2, f"Leverage is heavy at {F('Debt / equity')} debt-to-equity with net debt of {F('Net debt')}. Higher-for-longer rates make refinancing that debt more expensive."))
    pe = p.get("pe")
    if pe:
        if pe > 35:
            bear.append((min(3.5, 1 + (pe - 35) / 15), f"At {pe:.1f}x trailing earnings {F('Trailing P/E')}, the price already assumes years of flawless execution. Even a small miss compresses a multiple like this sharply."))
        elif pe < 18 and (g or 0) > 0:
            bull.append((2, f"The stock trades at only {pe:.1f}x trailing earnings {F('Trailing P/E')} despite growing; the market is pricing in a slowdown the numbers don't show."))
    fy = p.get("fcf_yield")
    if fy is not None:
        if fy > 0.05:
            bull.append((1.5, f"The free-cash-flow yield is {fy * 100:.1f}% {F('Free-cash-flow yield')}: you're being paid well in cash while you wait."))
        elif 0 < fy < 0.02:
            bear.append((1.5, f"The free-cash-flow yield is just {fy * 100:.1f}% {F('Free-cash-flow yield')}, below what a Treasury bill pays, for a far riskier asset."))
    r1 = p.get("ret_1y")
    if r1 is not None and r1 > 0.4:
        bear.append((1, f"The shares are up {r1 * 100:.0f}% in a year {F('1-year price return')}; a lot of the good news is already in the price."))
    sc = m.get("share_change")
    if sc is not None and sc < -0.01:
        bull.append((1, f"The diluted share count fell {abs(sc) * 100:.1f}% {F('Diluted share count change')}, so each share owns a growing slice of the business."))
    elif sc is not None and sc > 0.02:
        bear.append((1.5, f"Dilution: the share count rose {sc * 100:.1f}% {F('Diluted share count change')}, which quietly transfers value away from existing holders."))
    # Risk factors the company itself discloses
    rt = d.risk_text.lower()
    themes = [("competition", "competitive"), ("regulat", "regulatory"), ("china", "China exposure"), ("supply", "supply-chain"),
              ("customer concentration", "customer-concentration"), ("cybersecurity", "cybersecurity"), ("tariff", "tariff"), ("litigation", "litigation")]
    hits = [label for key, label in themes if rt.count(key) >= 3]
    if hits:
        q = _quote(d.risk_text, [k for k, _ in themes if rt.count(k) >= 3][0])
        bear.append((1 + 0.3 * len(hits), f"The company's own Risk Factors dwell on {', '.join(hits[:3])} risk. In its words: \"{q}\" [10-K]."))
    bull.sort(reverse=True)
    bear.sort(reverse=True)
    return {"bull": bull, "bear": bear}


def _quote(text: str, key: str) -> str:
    i = text.lower().find(key)
    if i < 0:
        return ""
    s = text.rfind(".", 0, i) + 1
    e = text.find(".", i)
    q = re.sub(r"\s+", " ", text[s:e if e > 0 else i + 200]).strip()
    return q[:260]


def offline_turn(d: Dossier, debate: Debate, side: str, stage: str) -> Iterator[str]:
    sig = _signals(d)
    mine, theirs = sig[side], sig["bear" if side == "bull" else "bull"]
    verb = "a buy" if side == "bull" else "one to avoid at this price"
    if not mine:
        out = f"The evidence gives the {side} side little to work with on {d.ticker}. I'll concede the numbers mostly point the other way."
    elif stage == "opening":
        out = f"{d.name} is {verb}. " + " ".join(t for _, t in mine[:3])
    elif stage == "rebuttal":
        if theirs:
            out = (f"My opponent leans on this: \"{theirs[0][1][:140]}…\" It's a fair point in isolation, but it ignores the bigger picture. "
                   + " ".join(t for _, t in mine[3:5] or mine[:1]))
        else:
            out = "The other side never engaged with the numbers. " + mine[0][1]
    else:
        out = f"Weigh the evidence and the {side} case is stronger. " + mine[0][1]
    for word in re.findall(r"\S+\s*", out):
        yield word


def offline_judge(d: Dossier, debate: Debate) -> dict:
    sig = _signals(d)
    sb, sr = sum(w for w, _ in sig["bull"]), sum(w for w, _ in sig["bear"])
    tot = (sb + sr) or 1
    winner = "tie" if abs(sb - sr) < 0.8 else ("bull" if sb > sr else "bear")

    def score(w, n):
        base = min(10, 4 + round(w))
        return {"evidence": base, "reasoning": min(10, base - 1 + (n > 2)), "rebuttal": max(3, base - 2), "risk_awareness": 5}

    return {
        "winner": winner,
        "confidence": int(50 + 50 * abs(sb - sr) / tot),
        "summary": f"Rule-based judge: the bull case carried {sb:.1f} points of evidence weight against {sr:.1f} for the bear.",
        "scores": {"bull": score(sb, len(sig["bull"])), "bear": score(sr, len(sig["bear"]))},
        "decisive_points": [t for _, t in (sig["bull"][:1] + sig["bear"][:1])],
        "unsupported_claims": [],
        "what_would_change_my_mind": "Add an Anthropic API key to get a full AI judge.",
    }


# ---------------------------------------------------------------- shared

CITE = re.compile(r"\[(F\d+)\]")
NUM = re.compile(r"(\$\s?\d[\d,\.]*\s?(?:[BMKT]|billion|million|trillion)?|\d+(?:\.\d+)?\s?%|\d+(?:\.\d+)?x\b)", re.I)


def integrity(d: Dossier, debate: Debate) -> dict:
    """Checks every citation exists and counts numbers stated without one nearby."""
    ids = d.fact_ids()
    out = {}
    for side in ("bull", "bear"):
        txt = " ".join(t.text for t in debate.turns if t.side == side)
        cites = CITE.findall(txt)
        bad = sorted({c for c in cites if c not in ids})
        uncited = 0
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            if NUM.search(sent) and not CITE.search(sent) and "[10-K]" not in sent:
                uncited += 1
        out[side] = {"citations": len(cites), "unique": len(set(cites)), "invalid": bad, "uncited_number_sentences": uncited,
                     "quotes": txt.count("[10-K]")}
    return out


def save(d: Dossier, debate: Debate) -> None:
    e = db.visitor_engine("finlab")
    with e.begin() as c:
        c.execute(text("""CREATE TABLE IF NOT EXISTS debates (id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, ticker TEXT, name TEXT,
                          mode TEXT, winner TEXT, confidence INTEGER, price REAL, payload TEXT)""") if e.dialect.name == "sqlite" else
                  text("""CREATE TABLE IF NOT EXISTS debates (id SERIAL PRIMARY KEY, created TEXT, ticker TEXT, name TEXT,
                          mode TEXT, winner TEXT, confidence INTEGER, price REAL, payload TEXT)"""))
        c.execute(text("INSERT INTO debates (created, ticker, name, mode, winner, confidence, price, payload) VALUES (:c,:t,:n,:m,:w,:cf,:p,:pl)"),
                  dict(c=datetime.now().isoformat(timespec="seconds"), t=d.ticker, n=d.name, m=debate.mode, w=debate.verdict.get("winner"),
                       cf=debate.verdict.get("confidence"), p=d.price.get("last"),
                       pl=json.dumps({"turns": [t.__dict__ for t in debate.turns], "verdict": debate.verdict, "integrity": debate.integrity})))


def history() -> list[dict]:
    e = db.visitor_engine("finlab")
    try:
        with e.connect() as c:
            return [dict(r._mapping) for r in c.execute(text("SELECT id, created, ticker, name, mode, winner, confidence, price, payload FROM debates ORDER BY id DESC LIMIT 50"))]
    except Exception:
        return []

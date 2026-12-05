from __future__ import annotations

import json
import re
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import llm, market, sec
from core import theme as T
from projects.debate import dossier as D
from projects.debate import engine as E


def _fmt(text: str) -> str:
    h = T.e(text).replace("\n", "<br>")
    h = re.sub(r"\[(F\d+)\]", r'<span class="mono fl-amber" style="font-size:.78em">[\1]</span>', h)
    h = h.replace("[10-K]", '<span class="mono" style="font-size:.78em;color:#4ea8ff">[10-K]</span>')
    return h


def _speech(side: str, stage: str, text: str, live: bool = False) -> str:
    cursor = '<span class="fl-amber">▍</span>' if live else ""
    return f'<div class="fl-speech {side}"><div class="who">{side} · {stage}</div>{_fmt(text)}{cursor}</div>'


@st.cache_data(ttl=3600, show_spinner=False)
def _dossier(ticker: str) -> dict:
    return D.build(ticker).to_dict()


def _to_dossier(d: dict) -> D.Dossier:
    facts = [D.Fact(**f) for f in d.pop("facts")]
    x = D.Dossier(**d)
    x.facts = facts
    return x


def render() -> None:
    T.header("01 · Equity research", "Bull vs. Bear",
             "Two AI analysts argue a stock using its real SEC filings. Every number must be cited to the evidence file; a third agent judges who argued better.",
             ["SEC EDGAR XBRL", "10-K text", "Claude", "yfinance", "Streamlit"])
    ai = llm.available()
    c1, c2, c3 = st.columns([2, 1, 1])
    ticker = c1.text_input("Ticker (US-listed)", value=st.session_state.get("deb_ticker", "COST"), max_chars=8).strip().upper()
    mode = c2.selectbox("Engine", ["Claude (AI agents)", "Offline (rule-based)"], index=0 if ai else 1, disabled=not ai,
                        help=None if ai else "Add ANTHROPIC_API_KEY to .env to use Claude.")
    c3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    go_btn = c3.button("Run debate", type="primary", use_container_width=True)
    if not ai:
        T.note("No ANTHROPIC_API_KEY found, so the debaters are a rule-based engine arguing from the same evidence. Add a key to .env for Claude agents.")
    if not st.session_state.get("_www_checked"):
        st.session_state["_www_ok"] = sec.www_ok()
        st.session_state["_www_checked"] = True
    if not st.session_state["_www_ok"]:
        T.note("10-K text is off: SEC's filing server needs a contact in SEC_USER_AGENT (.env). Numbers still come from SEC XBRL.")

    if go_btn and ticker:
        st.session_state["deb_ticker"] = ticker
        st.session_state.pop("deb_result", None)
        with st.spinner(f"Building the evidence file for {ticker} from EDGAR…"):
            try:
                dd = _dossier(ticker)
            except sec.SecError as ex:
                st.error(str(ex))
                return
            except Exception as ex:  # network etc.
                st.error(f"Couldn't build the evidence file: {ex}")
                return
        _run(_to_dossier(json.loads(json.dumps(dd))), "claude" if (ai and mode.startswith("Claude")) else "offline")
        return

    res = st.session_state.get("deb_result")
    tabs = st.tabs(["Debate", "Evidence", "History"])
    with tabs[0]:
        if res:
            d = _to_dossier(json.loads(json.dumps(res["dossier"])))
            _tape(d)
            for t in res["turns"]:
                st.markdown(_speech(t["side"], t["stage"], t["text"]), unsafe_allow_html=True)
            _verdict(res["verdict"], res["integrity"], res["mode"])
        else:
            st.markdown('<div class="fl-panel"><h4>How it works</h4><div class="fl-muted">Pick a ticker and run. FinLab pulls the last five 10-K years from SEC XBRL, '
                        'the Risk Factors and MD&A text from the latest 10-K, and price/valuation from Yahoo. Each number becomes a fact like [F7]. '
                        'The bull and bear take turns (opening, rebuttal, closing), and the judge scores evidence, reasoning, rebuttal and risk awareness, '
                        'and flags any claim that isn\'t backed by the evidence.</div></div>', unsafe_allow_html=True)
    with tabs[1]:
        if res:
            _evidence(_to_dossier(json.loads(json.dumps(res["dossier"]))))
        else:
            st.caption("Run a debate to see its evidence file.")
    with tabs[2]:
        _history()
    st.caption("Educational project. Not investment advice.")


def _run(d: D.Dossier, mode: str) -> None:
    _tape(d)
    debate = E.Debate(d.ticker, mode)
    turn_fn = E.claude_turn if mode == "claude" else E.offline_turn
    for side, stage in E.STAGES:
        slot = st.empty()
        buf = ""
        try:
            for chunk in turn_fn(d, debate, side, stage):
                buf += chunk
                slot.markdown(_speech(side, stage, buf, live=True), unsafe_allow_html=True)
        except llm.Refused:
            buf = buf or "(this agent declined to answer this turn)"
        except Exception as ex:
            st.error(f"The {side} agent failed: {ex}")
            return
        slot.markdown(_speech(side, stage, buf), unsafe_allow_html=True)
        debate.turns.append(E.Turn(side, stage, buf.strip()))
    with st.spinner("The judge is scoring the debate…"):
        try:
            debate.verdict = E.claude_judge(d, debate) if mode == "claude" else E.offline_judge(d, debate)
        except Exception as ex:
            st.warning(f"AI judge failed ({ex}); using the rule-based judge.")
            debate.verdict = E.offline_judge(d, debate)
    debate.integrity = E.integrity(d, debate)
    E.save(d, debate)
    st.session_state["deb_result"] = {"dossier": d.to_dict(), "turns": [t.__dict__ for t in debate.turns],
                                      "verdict": debate.verdict, "integrity": debate.integrity, "mode": mode}
    _verdict(debate.verdict, debate.integrity, mode)


def _tape(d: D.Dossier) -> None:
    p, m = d.price, d.metrics
    bits = [f"<b>{T.e(d.ticker)}</b> {T.e(d.name)}", f"PX <b>{T.money(p.get('last'), 2)}</b>",
            f"1Y <b class='{'fl-up' if (p.get('ret_1y') or 0) >= 0 else 'fl-down'}'>{T.pct(p.get('ret_1y'))}</b>",
            f"MCAP <b>{T.money(p.get('market_cap'))}</b>", f"P/E <b>{(p.get('pe') or 0):.1f}x</b>" if p.get("pe") else "P/E <b>—</b>",
            f"REV FY{m.get('fy')} <b>{T.money(m.get('revenue'))}</b>", f"GROWTH <b>{T.pct(m.get('rev_growth'))}</b>",
            f"10-K <b>{T.e(d.filing.get('filed', '—'))}</b>"]
    st.markdown('<div class="fl-tape">' + " &nbsp;│&nbsp; ".join(bits) + "</div>", unsafe_allow_html=True)


def _verdict(v: dict, integ: dict, mode: str) -> None:
    w = v.get("winner", "tie")
    tone = {"bull": "up", "bear": "down"}.get(w, "amber")
    st.markdown(f'<div class="fl-panel" style="margin-top:18px"><div class="fl-kicker">Judge\'s verdict · {"Claude" if mode == "claude" else "rule-based"}</div>'
                f'<div style="display:flex;align-items:center;gap:12px;margin:8px 0 6px">{T.badge(w.upper() + " WINS" if w != "tie" else "TIE", tone)}'
                f'<span class="mono fl-muted">confidence {v.get("confidence", "—")}%</span></div>'
                f'<div>{T.e(v.get("summary", ""))}</div></div>', unsafe_allow_html=True)
    sc = v.get("scores", {})
    crit = ["evidence", "reasoning", "rebuttal", "risk_awareness"]
    c1, c2 = st.columns([3, 2])
    with c1:
        f = go.Figure()
        for side, col in (("bull", T.C["up"]), ("bear", T.C["down"])):
            f.add_bar(name=side.title(), x=[c.replace("_", " ") for c in crit], y=[sc.get(side, {}).get(c, 0) for c in crit], marker_color=col)
        f.update_layout(barmode="group", yaxis_range=[0, 10], title="Scorecard (1–10)")
        T.fig(f, 300)
    with c2:
        tb = sum(sc.get("bull", {}).values())
        tr = sum(sc.get("bear", {}).values())
        T.cards([T.card("Bull total", f"{tb}/40", tone="up"), T.card("Bear total", f"{tr}/40", tone="down")])
        rowsx = []
        for side in ("bull", "bear"):
            i = integ.get(side, {})
            rowsx.append((f"{side.title()} citations", f"{i.get('citations', 0)} ({i.get('unique', 0)} unique)"))
            rowsx.append((f"{side.title()} invalid / uncited", f"{len(i.get('invalid', []))} / {i.get('uncited_number_sentences', 0)}"))
        st.markdown('<div class="fl-panel"><h4>Evidence integrity</h4>' + T.rows(rowsx) + "</div>", unsafe_allow_html=True)
    if v.get("decisive_points"):
        st.markdown("**Decisive points**")
        for p in v["decisive_points"]:
            st.markdown(f"- {p}")
    if v.get("unsupported_claims"):
        st.markdown("**Claims the judge found unsupported**")
        for c in v["unsupported_claims"]:
            st.markdown(f"- *{c['side']}*: {c['claim']}")
    if v.get("what_would_change_my_mind"):
        T.note("What would change the verdict: " + v["what_would_change_my_mind"])


def _evidence(d: D.Dossier) -> None:
    st.dataframe(pd.DataFrame([f.__dict__ for f in d.facts]).rename(columns={"id": "ID", "label": "Fact", "value": "Value", "source": "Source"}),
                 hide_index=True, use_container_width=True, height=380)
    c1, c2 = st.columns(2)
    with c1:
        rev, ni = d.annual.get("revenue", {}), d.annual.get("net_income", {})
        if rev:
            f = go.Figure()
            f.add_bar(name="Revenue", x=[f"FY{y}" for y in rev], y=list(rev.values()), marker_color=T.C["blue"])
            if ni:
                f.add_bar(name="Net income", x=[f"FY{y}" for y in ni], y=list(ni.values()), marker_color=T.C["amber"])
            f.update_layout(title="From the 10-Ks (USD)", barmode="group")
            T.fig(f, 300)
    with c2:
        h = market.history(d.ticker, date.today() - timedelta(days=370))
        if not h.empty:
            f = go.Figure(go.Scatter(x=h.index, y=h["Close"], line=dict(color=T.C["amber"], width=1.6), fill="tozeroy", fillcolor="rgba(245,176,65,.06)"))
            f.update_layout(title="1-year price", yaxis_title="USD")
            T.fig(f, 300)
    if d.filing:
        st.markdown(f"Latest 10-K filed **{d.filing.get('filed')}** · [open on EDGAR]({d.filing.get('url')})")
    if d.risk_text:
        with st.expander("Risk Factors excerpt the agents saw"):
            st.text(d.risk_text[:6000])
    if d.mdna_text:
        with st.expander("MD&A excerpt the agents saw"):
            st.text(d.mdna_text[:6000])


def _history() -> None:
    h = E.history()
    if not h:
        st.caption("No debates yet.")
        return
    df = pd.DataFrame(h)
    px_now = {}
    for t in df["ticker"].unique()[:20]:
        try:
            px_now[t] = market.info(t).get("currentPrice") or market.info(t).get("regularMarketPrice")
        except Exception:
            pass
    df["price now"] = df["ticker"].map(px_now)
    df["move since"] = (df["price now"] / df["price"] - 1).map(lambda x: T.pct(x))
    st.dataframe(df[["created", "ticker", "name", "mode", "winner", "confidence", "price", "price now", "move since"]], hide_index=True, use_container_width=True)
    T.note("'Move since' lets you check later whether the winning side called it.")

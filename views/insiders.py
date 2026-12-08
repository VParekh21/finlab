from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import db, sec
from core import theme as T
from projects.insiders import alerts, backtest, clusters, data, example


@st.cache_data(ttl=600, show_spinner=False)
def _trades(version: int) -> pd.DataFrame:
    return data.trades()


def render() -> None:
    T.header("03 · Market signals", "Insider Cluster Radar",
             "Executives file a Form 4 within two business days of trading their own stock. When three or more insiders at one company "
             "buy on the open market within two weeks, FinLab raises an alert and tracks whether it beat the market.",
             ["SEC EDGAR Form 4", "pandas", "PostgreSQL / SQLite", "yfinance", "Streamlit"])
    ver = st.session_state.setdefault("ins_ver", 0)
    tr = _trades(ver)
    demo = bool(st.session_state.get("ins_example"))
    if demo:
        tr = example.trades()
        tr["trade_date"] = pd.to_datetime(tr["trade_date"]).dt.date
        tr["filing_date"] = pd.to_datetime(tr["filing_date"]).dt.date
        st.warning("Example data: every company, person and trade on this page is invented to show how the radar works.")
        if st.button("Leave the example"):
            st.session_state["ins_example"] = False
            st.rerun()
    with st.expander("Detection settings", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        p = clusters.Params(window_days=c1.slider("Max gap between buys (days)", 3, 45, 14), min_insiders=c2.slider("Min insiders", 2, 6, 3),
                            min_value=c3.number_input("Min $ per insider", 0, 1_000_000, 25_000, step=5_000),
                            include_ten_pct=c4.toggle("Count 10% holders", False))
    t_radar, t_bt, t_co, t_data = st.tabs(["Radar", "Backtest", "Company", "Data"])
    with t_data:
        _data_tab(tr)
    if tr.empty:
        with t_radar:
            st.markdown('<div class="fl-panel"><h4>No insider data yet</h4><div class="fl-muted">Try the radar on invented example '
                        'trades, or open the Data tab to load real SEC filings.</div></div>', unsafe_allow_html=True)
            if st.button("Try with example data", type="primary"):
                st.session_state["ins_example"] = True
                st.rerun()
        return
    cl = clusters.find(tr, p)
    with t_radar:
        _radar(tr, cl)
    with t_bt:
        if demo:
            T.note("The backtest needs real companies and prices, so it is off while you're looking at the example.")
        else:
            _backtest(cl)
    with t_co:
        _company(tr, cl)


def _radar(tr: pd.DataFrame, cl: pd.DataFrame) -> None:
    buys = tr[tr["code"] == "P"]
    sells = tr[tr["code"] == "S"]
    latest = max(tr["filing_date"])
    T.cards([
        T.card("Clusters found", f"{len(cl)}", f"in {tr['issuer_cik'].nunique():,} companies", "amber"),
        T.card("Open-market buys", f"{len(buys):,}", T.money(float((buys['shares'] * buys['price']).sum()))),
        T.card("Open-market sells", f"{len(sells):,}", T.money(float((sells['shares'] * sells['price']).sum()))),
        T.card("Buy / sell ratio", f"{len(buys) / max(1, len(sells)):.2f}", "by number of trades"),
        T.card("Data through", f"{latest}", "latest filing date"),
    ])
    fresh = alerts.fresh(cl, days=14, min_score=0)
    st.markdown(f"#### Live alerts {T.badge(str(len(fresh)) + ' in last 14 days', 'up' if len(fresh) else 'muted')}", unsafe_allow_html=True)
    if fresh.empty:
        T.note("No cluster buys filed in the last 14 days in the loaded data. Scan the latest Form 4s in the Data tab to refresh.")
    else:
        for r in fresh.head(8).itertuples():
            st.markdown(f'<div class="fl-panel" style="border-left:3px solid var(--up)"><div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap">'
                        f'<b>{T.e(r.ticker or "—")} · {T.e(r.issuer)}</b><span class="mono fl-amber">score {r.score:.0f}</span></div>'
                        f'<div class="mono fl-muted" style="font-size:.8rem;margin:4px 0">{r.insiders} insiders · {T.money(r.total_value)} · {r.start} → {r.end} · filed {r.signal_date}'
                        f'{" · C-suite" if r.c_suite else ""}</div><div style="font-size:.85rem">{T.e(r.who)}</div></div>', unsafe_allow_html=True)
        new = fresh.head(0) if st.session_state.get("ins_example") else alerts.unsent(fresh)
        if len(new) and st.button(f"Mark {len(new)} as alerted" + (" and post to webhook" if alerts.env("ALERT_WEBHOOK_URL") else "")):
            st.success(f"Sent {alerts.send(new)} alerts.")
    st.markdown("#### All clusters")
    show = cl[["signal_date", "ticker", "issuer", "insiders", "c_suite", "total_value", "avg_price", "score", "start", "end", "who"]].copy()
    st.dataframe(show, hide_index=True, width="stretch", height=380,
                 column_config={"total_value": st.column_config.NumberColumn("total $", format="$%,.0f"),
                                "avg_price": st.column_config.NumberColumn(format="$%.2f"),
                                "score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
    daily = buys.assign(d=pd.to_datetime(buys["trade_date"])).groupby(pd.Grouper(key="d", freq="W"))["owner_cik"].count()
    dsell = sells.assign(d=pd.to_datetime(sells["trade_date"])).groupby(pd.Grouper(key="d", freq="W"))["owner_cik"].count()
    f = go.Figure()
    f.add_bar(x=daily.index, y=daily, name="buys", marker_color=T.C["up"])
    f.add_bar(x=dsell.index, y=-dsell, name="sells", marker_color=T.C["down"])
    f.update_layout(title="Insider trades per week (sells shown below zero)", barmode="relative")
    T.fig(f, 280)


def _backtest(cl: pd.DataFrame) -> None:
    T.note("Entry = the close after the last Form 4 in the cluster was filed, so nothing is used before the public could see it. "
           "Excess return = stock minus SPY over the same days. Up to 150 highest-scoring clusters older than 5 weeks.")
    if st.button("Run backtest", type="primary"):
        with st.spinner("Downloading prices…"):
            st.session_state["ins_bt"] = backtest.run(cl)
    bt = st.session_state.get("ins_bt")
    if bt is None:
        return
    if bt.empty:
        st.warning("Not enough clusters old enough to measure yet. Load more quarters.")
        return
    s = backtest.summary(bt)
    cards = []
    for r in s.itertuples():
        cards += [T.card(f"Mean excess · {r.horizon}", T.pct(r._3), f"median {T.pct(r._4)} · n={r.n}", T.tone(r._3)),
                  T.card(f"Beat SPY · {r.horizon}", f"{r._5 * 100:.0f}%", f"t-stat {r._6:.2f}")]
    T.cards(cards)
    col = "excess 3 months" if bt["excess 3 months"].notna().any() else "excess 1 month"
    x = bt.dropna(subset=[col])
    f = go.Figure(go.Scatter(x=x["score"], y=x[col] * 100, mode="markers", text=x["ticker"],
                             marker=dict(color=[T.C["up"] if v > 0 else T.C["down"] for v in x[col]], size=8, opacity=.8),
                             hovertemplate="%{text}: score %{x:.0f}, %{y:.1f}% vs SPY<extra></extra>"))
    f.add_hline(y=0, line_color=T.C["line2"])
    f.update_layout(title=f"Does a higher score mean a better {col.replace('excess ', '')}?", xaxis_title="cluster score", yaxis_title="% vs SPY")
    T.fig(f, 340)
    T.note("Read the t-stat honestly: below ~2 the average could easily be luck. Small samples (one quarter) prove nothing either way.")
    st.dataframe(bt[["signal_date", "ticker", "insiders", "score", "total_value", "ret 1 month", "excess 1 month", "ret 3 months", "excess 3 months"]],
                 hide_index=True, width="stretch")


def _company(tr: pd.DataFrame, cl: pd.DataFrame) -> None:
    tickers = sorted(t for t in tr["ticker"].dropna().unique() if t)
    default = cl["ticker"].iloc[0] if len(cl) and cl["ticker"].iloc[0] in tickers else (tickers[0] if tickers else None)
    t = st.selectbox("Company", tickers, index=tickers.index(default) if default else 0)
    if not t:
        return
    g = tr[tr["ticker"] == t].sort_values("trade_date")
    from core import market

    try:
        if st.session_state.get("ins_example"):
            raise LookupError("no prices for invented companies")
        h = market.history(t.replace(".", "-"), pd.to_datetime(g["trade_date"]).min() - pd.Timedelta(days=30))
    except Exception:
        h = pd.DataFrame()
    f = go.Figure()
    if not h.empty:
        f.add_scatter(x=h.index, y=h["Close"], name="price", line=dict(color=T.C["muted"], width=1.4))
    for code, col, sym in (("P", T.C["up"], "triangle-up"), ("S", T.C["down"], "triangle-down")):
        x = g[g["code"] == code]
        f.add_scatter(x=pd.to_datetime(x["trade_date"]), y=x["price"], mode="markers", name="buy" if code == "P" else "sell",
                      marker=dict(color=col, symbol=sym, size=[max(7, min(26, (v / 2e4) ** .5)) for v in x["shares"] * x["price"]]),
                      text=x["owner_name"] + " · $" + (x["shares"] * x["price"]).map("{:,.0f}".format), hovertemplate="%{text}<extra></extra>")
    f.update_layout(title=f"{t}: insider trades on the price chart (marker size = $ value)")
    T.fig(f, 360)
    st.dataframe(g[["trade_date", "filing_date", "owner_name", "title", "relationship", "code", "shares", "price", "owned_after"]].iloc[::-1],
                 hide_index=True, width="stretch")


def _data_tab(tr: pd.DataFrame) -> None:
    eng = data.E
    st.markdown(f"Storage: **{db.kind(eng)}** · {len(tr):,} trades loaded · sources: {', '.join(sorted(data.loaded_sources())) or 'none'}")
    if not st.session_state.get("_www_checked"):
        st.session_state["_www_ok"] = sec.www_ok()
        st.session_state["_www_checked"] = True
    if not st.session_state["_www_ok"]:
        st.info("Live SEC downloads are switched off on this copy: SEC requires every app to give a contact address. "
                "If you run FinLab yourself, set SEC_USER_AGENT=\"Your Name your@email.com\" and restart.")
        return
    c1, c2 = st.columns(2)
    with c1:
        qs = st.multiselect("Quarterly SEC datasets", data.quarters(12), default=[])
        if st.button("Load quarters", type="primary", disabled=not qs):
            for q in qs:
                with st.spinner(f"Downloading and parsing {q}…"):
                    try:
                        n = data.save(data.load_quarter(q))
                        st.success(f"{q}: {n:,} buys and sells")
                    except Exception as ex:
                        st.error(f"{q}: {ex}")
            st.session_state["ins_ver"] += 1
            st.rerun()
    with c2:
        days = st.slider("Scan latest Form 4 filings (business days)", 1, 5, 1)
        if st.button("Scan EDGAR now"):
            bar = st.progress(0.0, "Reading the EDGAR daily index…")
            df = data.load_live(days, lambda f, m: bar.progress(min(1.0, f), m))
            bar.empty()
            st.success(f"Saved {data.save(df):,} buys and sells from the last {days} business day(s).")
            st.session_state["ins_ver"] += 1
            st.rerun()
    T.note("Daily alerts without the app open: `python -m projects.insiders.cli scan --days 2` from cron or launchd. "
           "Set DATABASE_URL to keep the data in PostgreSQL, ALERT_WEBHOOK_URL to post alerts to Discord or Slack.")

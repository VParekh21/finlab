from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from projects.inflation import bls, catalog, index, receipts, sample, store


def render() -> None:
    T.header("02 · Household economics", "Personal Inflation",
             "Scan your grocery receipts. FinLab reads every line with OCR, builds a price index from what you actually buy, "
             "and compares your inflation rate with the official CPI.",
             ["Tesseract OCR", "pandas", "BLS CPI API", "Chained price index", "Streamlit"])
    items = store.items()
    t_over, t_scan, t_basket, t_method = st.tabs(["Your rate", "Scan receipts", "Basket", "Method"])
    with t_scan:
        _scan(items)
    with t_basket:
        _basket(items)
    with t_method:
        st.markdown(index.__doc__)
        T.note("CPI comes from the US Bureau of Labor Statistics (CPI-U, not seasonally adjusted). Each item is mapped to its CPI "
               "category by keyword so you can compare category by category. Indian users: the same method works against MOSPI's CPI; the BLS series are the default.")
    with t_over:
        if items.empty:
            st.markdown('<div class="fl-panel"><h4>No receipts yet</h4><div class="fl-muted">Scan receipts in the next tab, '
                        'or load a two-year sample (53 generated receipt images, read by the same OCR pipeline).</div></div>', unsafe_allow_html=True)
            if st.button("Load 2-year sample receipts", type="primary"):
                _load_sample()
                st.rerun()
        else:
            _overview(items)


def _load_sample() -> None:
    store.clear("sample")
    trips = sample.trips()
    bar = st.progress(0.0, "Reading sample receipts with Tesseract…")
    known: list[str] = []
    for i, t in enumerate(trips):
        p = receipts.parse(receipts.ocr(sample.render(t, i)))
        names = receipts.match_names([x["name"] for x in p["items"]], known)
        for x in p["items"]:
            x["name"] = names[x["name"]]
        known = sorted(set(known) | set(names.values()))
        store.add_receipt(p["date"] or t["date"], p["store"], p["items"], "sample")
        bar.progress((i + 1) / len(trips), f"Receipt {i + 1}/{len(trips)} · {len(p['items'])} items")
    bar.empty()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _cpi(start_year: int, end_year: int) -> pd.DataFrame:
    return bls.fetch(list(catalog.all_series().values()), start_year, end_year)


def _overview(items: pd.DataFrame) -> None:
    prices = index.monthly_prices(items)
    w = index.weights(items)
    personal = index.chained_index(prices, w)
    try:
        cpi = _cpi(personal.index.min().year - 1, max(personal.index.max().year, pd.Timestamp.today().year))
    except Exception as ex:
        st.warning(f"Couldn't reach the BLS API ({ex}); showing your index only.")
        cpi = pd.DataFrame()
    s = catalog.all_series()
    all_id, food_id = s["CPI-U, all items"], s["CPI-U, food at home"]

    p_yoy = index.yoy(personal)
    last_cpi = cpi.index.max() if not cpi.empty else None
    ref = min(personal.index.max(), last_cpi) if last_cpi is not None else personal.index.max()
    you = p_yoy.get(ref)
    c_all = (cpi[all_id] / cpi[all_id].shift(12) - 1).get(ref) if not cpi.empty else None
    c_food = (cpi[food_id] / cpi[food_id].shift(12) - 1).get(ref) if not cpi.empty else None
    gap = (you - c_all) if you is not None and c_all is not None else None
    T.cards([
        T.card(f"Your inflation · 12m to {ref:%b %Y}", T.pct(you), f"annualized over all data: {T.pct(index.annualized(personal))}", "amber"),
        T.card("CPI-U all items", T.pct(c_all), "BLS, same month"),
        T.card("CPI-U food at home", T.pct(c_food), "BLS, same month"),
        T.card("Your gap vs CPI", (f"{gap * 100:+.1f} pts" if gap is not None else "—"), "you feel more inflation" if (gap or 0) > 0 else "you feel less inflation",
               "down" if (gap or 0) > 0 else "up"),
        T.card("Receipts / items", f"{items['receipt_id'].nunique()} / {len(items)}", f"{items['name'].nunique()} distinct products"),
    ])

    f = go.Figure()
    f.add_scatter(x=personal.index, y=personal, name="Your basket", line=dict(color=T.C["amber"], width=2.6))
    if not cpi.empty:
        base = personal.index.min()
        for sid, name, col in ((all_id, "CPI-U all items", T.C["blue"]), (food_id, "CPI-U food at home", T.C["violet"])):
            ser = cpi[sid].loc[base:]
            if len(ser):
                f.add_scatter(x=ser.index, y=ser / ser.iloc[0] * 100, name=name, line=dict(color=col, width=1.6, dash="dot"))
    f.update_layout(title="Price level, rebased to 100 at your first receipt", yaxis_title="index")
    T.fig(f, 360)

    c1, c2 = st.columns(2)
    tbl = index.item_table(items)
    with c1:
        top = tbl.dropna(subset=["annual trend"]).sort_values("annual trend")
        f = go.Figure(go.Bar(y=top["item"], x=top["annual trend"] * 100, orientation="h",
                             marker_color=[T.C["down"] if v > 0 else T.C["up"] for v in top["annual trend"]],
                             hovertemplate="%{y}: %{x:.1f}%/yr<extra></extra>"))
        f.update_layout(title="Price trend by item (%/yr)", xaxis_ticksuffix="%")
        T.fig(f, max(300, 22 * len(top)))
    with c2:
        rows = []
        cats = index.by_category(items)
        for cat, ser in cats.items():
            y = index.yoy(ser).get(ref)
            sid = catalog.series_for(cat)
            off = (cpi[sid] / cpi[sid].shift(12) - 1).get(ref) if sid and not cpi.empty and sid in cpi else None
            rows.append({"category": cat, "you": y, "CPI": off, "share": float(items[items["category"] == cat]["total"].sum() / items["total"].sum())})
        cdf = pd.DataFrame(rows).sort_values("share", ascending=False)
        f = go.Figure()
        f.add_bar(name="You", y=cdf["category"], x=cdf["you"] * 100, orientation="h", marker_color=T.C["amber"])
        f.add_bar(name="CPI", y=cdf["category"], x=cdf["CPI"] * 100, orientation="h", marker_color=T.C["blue"])
        f.update_layout(title=f"12-month inflation by category, {ref:%b %Y}", barmode="group", xaxis_ticksuffix="%")
        T.fig(f, 360)
    drivers = tbl.head(3)
    if len(drivers):
        T.note("Biggest drivers of your inflation: " + ", ".join(f"{r['item']} ({T.pct(r['annual trend'])}/yr, {r['spend share'] * 100:.0f}% of spend)"
                                                                for _, r in drivers.iterrows() if r["annual trend"] is not None))
    if (items["source"] == "sample").any():
        T.note("You're looking at generated sample receipts. Clear them in the Basket tab and scan your own.")


def _scan(items: pd.DataFrame) -> None:
    files = st.file_uploader("Receipt photos or scans", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    if not files:
        T.note("Tip: photograph receipts flat, in good light, filling the frame. Each line is read with Tesseract; you can fix anything it misreads before saving.")
        return
    known = sorted(items["name"].unique()) if not items.empty else []
    for i, fobj in enumerate(files):
        key = f"rcpt-{fobj.name}-{fobj.size}"
        if key not in st.session_state:
            with st.spinner(f"Reading {fobj.name}…"):
                p = receipts.parse(receipts.ocr(fobj.getvalue()))
            names = receipts.match_names([x["name"] for x in p["items"]], known)
            for x in p["items"]:
                x["name"] = names[x["name"]]
            st.session_state[key] = p
        p = st.session_state[key]
        with st.expander(f"{fobj.name} · {p['store']} · {len(p['items'])} items", expanded=i == 0):
            c1, c2 = st.columns([1, 2])
            c1.image(fobj.getvalue(), use_container_width=True)
            with c2:
                d = st.date_input("Date", value=p["date"] or receipts.today(), key=key + "-d")
                s = st.text_input("Store", value=p["store"], key=key + "-s")
                df = pd.DataFrame(p["items"] or [{"name": "", "qty": 1.0, "unit_price": 0.0, "total": 0.0, "category": catalog.OTHER, "raw": ""}])
                ed = st.data_editor(df[["name", "qty", "unit_price", "total", "category", "raw"]], num_rows="dynamic", key=key + "-e",
                                    column_config={"category": st.column_config.SelectboxColumn(options=list(catalog.CATEGORIES) + [catalog.OTHER])},
                                    use_container_width=True, hide_index=True)
                ok = p["total"] is None or abs(p["total"] - ed["total"].sum()) < 0.02
                st.markdown(T.badge("totals match" if ok else f"items add to {ed['total'].sum():.2f}, receipt says {p['total']:.2f} · check lines",
                                    "up" if ok else "amber"), unsafe_allow_html=True)
                if st.button("Save receipt", key=key + "-save", type="primary"):
                    rows = [r for r in ed.to_dict("records") if r["name"] and r["total"]]
                    store.add_receipt(d, s, rows, "scan")
                    st.success(f"Saved {len(rows)} items.")
                    del st.session_state[key]


def _basket(items: pd.DataFrame) -> None:
    if items.empty:
        st.caption("Nothing saved yet.")
        return
    T.note("Every saved line. Fix a name to merge two products, or a category to change which CPI series it's compared with.")
    ed = st.data_editor(items, use_container_width=True, hide_index=True, num_rows="dynamic", height=420,
                        column_config={"category": st.column_config.SelectboxColumn(options=list(catalog.CATEGORIES) + [catalog.OTHER])})
    c1, c2, c3 = st.columns(3)
    if c1.button("Save edits", type="primary"):
        store.replace_all(ed)
        st.rerun()
    if c2.button("Remove sample receipts"):
        store.clear("sample")
        st.rerun()
    c3.download_button("Download CSV", items.to_csv(index=False), "my_basket.csv", "text/csv")

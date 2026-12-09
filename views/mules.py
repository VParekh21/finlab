from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.config import CLOUD
from core.heavy import one_at_a_time
from projects.mules import features, models, neo4j_export, rings, simulate


# On the free cloud the simulated network shares the one-large-thing-in-memory slot with Whisper and FinBERT (core/heavy.py).
_keep = one_at_a_time if CLOUD else st.cache_resource(show_spinner=False, max_entries=2)


@_keep
def _pipeline(region: str, n_people: int, n_rings: int, seed: int) -> dict:
    L = simulate.LOCALES[region]
    acc, tx = simulate.simulate(simulate.SimParams(n_people=n_people, n_rings=n_rings, seed=seed, region=region))
    f, g = features.build(acc, tx, L.bands)
    tr, te = models.split(acc, seed)
    res = [models.txn_level(tx, acc, tr, seed, L.bands), models.graph_gbm(f, acc, tr, seed), models.gnn(f, tx, acc, tr, seed)]
    ev = pd.DataFrame([models.evaluate(r, acc, te) for r in res])
    brk = models.breakdown(res, acc, te, L.ring_types, layered=region == "india")
    best = res[2]
    found = rings.detect(g, best.scores, best.threshold)
    desc = pd.DataFrame([rings.describe(r, g, tx, acc, f) for r in found])
    return {"acc": acc, "tx": tx, "f": f, "g": g, "res": res, "ev": ev, "rings": found, "desc": desc, "test": te, "brk": brk, "L": L}


@st.cache_resource(show_spinner=False, max_entries=2)
def _uploaded(raw: bytes, region: str) -> dict:
    import io

    tx = pd.read_csv(io.BytesIO(raw))
    tx.columns = [c.lower().strip() for c in tx.columns]
    tx = tx.rename(columns={"timestamp": "ts", "from": "src", "to": "dst", "time": "ts", "date": "ts"})
    tx["ts"] = pd.to_datetime(tx["ts"])
    ids = pd.Index(pd.unique(pd.concat([tx["src"], tx["dst"]])))
    m = {a: i for i, a in enumerate(ids)}
    tx["src"], tx["dst"] = tx["src"].map(m), tx["dst"].map(m)
    acc = pd.DataFrame({"account": range(len(ids)), "label": ids.astype(str), "kind": "account", "age_days": 1000, "device": [f"d{i}" for i in range(len(ids))],
                        "is_mule": 0, "ring": -1, "role": "account"})
    f, g = features.build(acc, tx, simulate.LOCALES[region].bands)
    s = features.heuristic(f)
    thr = float(s.quantile(0.98))
    found = rings.detect(g, s, thr)
    return {"acc": acc, "tx": tx, "f": f, "g": g, "scores": s, "thr": thr, "rings": found, "L": simulate.LOCALES[region]}


def render() -> None:
    T.header("04 · Financial crime", "Mule Ring Detector",
             "Fraud teams usually score one payment at a time. Money mules hide in the pattern instead: money that lands in an account "
             "and leaves within hours, through accounts that pay each other. FinLab maps payments as a network to catch whole rings. "
             "The India version follows UPI limits and the Layer 1 → 2 → 3 pattern India's cybercrime centre (I4C) describes.",
             ["NetworkX", "PyTorch Geometric · GraphSAGE", "scikit-learn", "Neo4j", "Streamlit"])
    region = st.segmented_control("Payment system", list(simulate.LOCALES), default="india",
                                  format_func=lambda k: simulate.LOCALES[k].label, key="mule_region") or "india"
    with st.expander("Simulation & data", expanded=False):
        c1, c2, c3 = st.columns(3)
        n_people = c1.select_slider("People in the network", [1000, 2000, 3000] if CLOUD else [1000, 2000, 3000, 5000], 3000)
        n_rings = c2.slider("Hidden mule rings", 4, 30, 14)
        seed = c3.number_input("Random seed", 0, 999, 11)
        up = st.file_uploader("Or score your own payments CSV (columns: src, dst, amount, timestamp)", type="csv")
    if up is not None:
        _upload_mode(up, region)
        return
    with st.spinner("Simulating the payment network, building graph features, training a GNN…"):
        P = _pipeline(region, n_people, n_rings, int(seed))
    t_res, t_rings, t_net, t_feat, t_neo, t_how = st.tabs(["Results", "Rings", "Network", "Features", "Neo4j", "Method"])
    with t_res:
        _results(P)
    with t_rings:
        _rings(P)
    with t_net:
        _network_overview(P)
    with t_feat:
        _features(P)
    with t_neo:
        best = P["res"][2]
        _neo(P["acc"], P["tx"], best.scores, best.threshold)
    with t_how:
        st.markdown(simulate.__doc__ + "\n\n" + models.__doc__)
        T.note("Evaluation splits by ring: no model is tested on a ring it saw members of during training. "
               "Thresholds are picked on training accounts only. All data on this page is synthetic.")


def _results(P: dict) -> None:
    acc, tx, ev = P["acc"], P["tx"], P["ev"]
    T.cards([
        T.card("Accounts", f"{len(acc):,}", f"{acc['is_mule'].sum()} are mules"),
        T.card("Payments", f"{len(tx):,}", T.money(float(tx['amount'].sum()), cur=P["L"].cur)),
        T.card("Mule payments", f"{int(tx['fraud'].sum()):,}", f"{tx['fraud'].mean() * 100:.2f}% of all"),
        T.card("Rings found (GNN)", f"{len(P['rings'])}", f"{acc.loc[acc['ring'] >= 0, 'ring'].nunique()} hidden", "amber"),
    ])
    f = go.Figure()
    for col, color in (("precision", T.C["blue"]), ("recall", T.C["violet"]), ("F1", T.C["amber"]), ("rings caught", T.C["up"])):
        f.add_bar(name=col, x=["Single payments", "Graph features", "GNN"], y=ev[col], marker_color=color, text=(ev[col] * 100).round(0).astype(int).astype(str) + "%",
                  textposition="outside", textfont=dict(family="JetBrains Mono", size=10))
    f.update_layout(barmode="group", yaxis_range=[0, 1.12], yaxis_tickformat=".0%", title="Held-out accounts: who catches the mules?")
    T.fig(f, 360)
    show = ev.copy()
    for c in ("PR-AUC", "precision", "recall", "F1", "rings caught"):
        show[c] = show[c].map(lambda v: f"{v:.1%}")
    st.dataframe(show, hide_index=True, width="stretch")
    a, b = ev.iloc[0], ev.iloc[2]
    T.note(f"Looking at one payment at a time catches {a['recall']:.0%} of mules at {a['precision']:.0%} precision. "
           f"Looking at the network, the GNN catches {b['recall']:.0%} at {b['precision']:.0%} precision. "
           "Mule payments look ordinary on their own; the giveaway is the shape of the flow.")
    _breakdown(P)


def _breakdown(P: dict) -> None:
    b = P["brk"].copy()
    names = {"Single transactions (IsolationForest)": "single payments", "Graph features + gradient boosting": "graph features",
             "GraphSAGE GNN (PyTorch Geometric)": "GNN"}
    b = b.rename(columns=names)
    st.markdown('<div class="fl-kicker" style="margin-top:18px">Who gets caught</div>', unsafe_allow_html=True)
    show = b.copy()
    for c in names.values():
        show[c] = show[c].map(lambda v: f"{v:.0%}")
    st.dataframe(show, width="stretch", column_config={"mules": st.column_config.NumberColumn("held-out mules")})
    if P["L"].key == "india":
        l1 = b[b.index.str.startswith("L1")]
        rest = b[b.index.str.startswith(("L2", "L3"))]
        if len(l1) and len(rest):
            T.note(f"Layer 1 accounts are the hardest for the network model ({l1['GNN'].iloc[0]:.0%} caught): they touch the victims only once or twice "
                   f"before passing money on. Layers 2 and 3 are much easier ({rest['GNN'].min():.0%}–{rest['GNN'].max():.0%}). Victim complaints work the other way "
                   "round: they name Layer 1 directly. The two approaches fill each other's gaps.")


def _ring_fig(P: dict, members: set, title: str) -> go.Figure:
    g, acc = P["g"], P["acc"].set_index("account")
    scores = P["res"][2].scores if "res" in P else P["scores"]
    nbr = set()
    for v in members:
        nbr |= set(g.predecessors(v)) | set(g.successors(v))
    nodes = list(members | {n for n in nbr if acc.loc[n, "kind"] in ("person", "exchange", "account", "atm")})
    sub = g.subgraph(nodes)
    pos = nx.spring_layout(sub, seed=3, k=1.4 / np.sqrt(max(len(nodes), 1)), weight=None)
    ex, ey, mx, my = [], [], [], []
    for u, v in sub.edges():
        inside = u in members and v in members
        (ex if not inside else mx).extend([pos[u][0], pos[v][0], None])
        (ey if not inside else my).extend([pos[u][1], pos[v][1], None])
    fig = go.Figure()
    fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color=T.C["line2"], width=1), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=mx, y=my, mode="lines", line=dict(color=T.C["amber"], width=2), hoverinfo="skip", name="flow inside ring")
    cash = {n for n in nodes if n not in members and acc.loc[n, "kind"] in ("atm", "exchange")}
    groups = {"flagged ring member": [n for n in nodes if n in members],
              "pays into ring": [n for n in nodes if n not in members and n not in cash and any(n in g.predecessors(m) for m in members)],
              "paid by ring": [n for n in nodes if n not in members and n not in cash and not any(n in g.predecessors(m) for m in members)],
              "cash-out (ATM / crypto)": sorted(cash)}
    colors = {"flagged ring member": T.C["down"], "pays into ring": T.C["blue"], "paid by ring": T.C["violet"], "cash-out (ATM / crypto)": T.C["amber"]}
    for name, ns in groups.items():
        if not ns:
            continue
        fig.add_scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers", name=name,
                        marker=dict(size=[16 if n in members else 11 if n in cash else 8 for n in ns], color=colors[name], line=dict(color=T.C["bg"], width=1),
                                    symbol="diamond" if name.startswith("cash") else "circle"),
                        text=[f"acct {acc.loc[n, 'label'] if 'label' in acc else n} · score {scores.get(n, 0):.2f} · age {acc.loc[n, 'age_days']}d" for n in ns],
                        hovertemplate="%{text}<extra></extra>")
    fig.update_layout(title=title, xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def _rings(P: dict) -> None:
    d = P["desc"]
    if d.empty:
        st.info("No rings detected.")
        return
    show = d.copy()
    show.insert(0, "ring", [f"R{i + 1}" for i in range(len(d))])
    show["precision"] = (show["true mules"] / show["size"]).map("{:.0%}".format)
    cur = P["L"].cur
    st.dataframe(show.drop(columns=["matches ring"]), hide_index=True, width="stretch",
                 column_config={"money in": st.column_config.NumberColumn(format=f"{cur}%,.0f"), "moved inside": st.column_config.NumberColumn(format=f"{cur}%,.0f"),
                                "cashed out": st.column_config.NumberColumn(format=f"{cur}%,.0f"),
                                "median hold (h)": st.column_config.NumberColumn(format="%.1f")})
    i = st.selectbox("Look at ring", range(len(d)), format_func=lambda i: f"R{i + 1} · {d.iloc[i]['shape']} · {d.iloc[i]['size']} accounts")
    r = d.iloc[i]
    T.fig(_ring_fig(P, P["rings"][i], f"R{i + 1}: {r['shape']} · {r['victims / sources']} accounts pay in · {T.money(r['cashed out'], cur=cur)} cashed out"), 460)
    m = P["tx"][P["tx"]["src"].isin(P["rings"][i]) | P["tx"]["dst"].isin(P["rings"][i])].sort_values("ts")
    kinds = P["acc"].set_index("account")["kind"]
    m = m[m["fraud"] == 1].head(200).assign(to_kind=lambda d: d["dst"].map(kinds))
    st.dataframe(m, hide_index=True, width="stretch", height=240,
                 column_config={"amount": st.column_config.NumberColumn(format=f"{cur}%,.2f"), "to_kind": "paid to"})


def _network_overview(P: dict) -> None:
    best = P["res"][2]
    flagged = set(best.scores.index[best.scores >= best.threshold])
    T.note(f"The {len(flagged)} accounts the GNN flags, with everyone they paid or were paid by. Ordinary payments in grey; ring flows in amber.")
    T.fig(_ring_fig(P, flagged, "Flagged accounts and their neighbourhood"), 620)


def _features(P: dict) -> None:
    from sklearn.metrics import roc_auc_score

    f, acc = P["f"], P["acc"].set_index("account")
    y = acc["is_mule"].reindex(f.index)
    auc = pd.Series({c: max(roc_auc_score(y, f[c]), 1 - roc_auc_score(y, f[c])) for c in f.columns}).sort_values()
    fig = go.Figure(go.Bar(x=auc.values, y=auc.index, orientation="h", marker_color=T.C["amber"]))
    fig.update_layout(title="How well each feature separates mules on its own (AUC, 0.5 = useless)", xaxis_range=[0.5, 1])
    T.fig(fig, 420)
    c = st.selectbox("Compare a feature", list(f.columns), index=list(f.columns).index("fast_forward"))
    fig = go.Figure()
    fig.add_histogram(x=f.loc[y == 0, c], name="legit", marker_color=T.C["blue"], opacity=.6, histnorm="probability")
    fig.add_histogram(x=f.loc[y == 1, c], name="mule", marker_color=T.C["down"], opacity=.7, histnorm="probability")
    fig.update_layout(barmode="overlay", title=c)
    T.fig(fig, 300)


def _neo(acc, tx, scores, thr) -> None:
    st.markdown("Explore the graph in Neo4j: cycles, pass-through chains and shared devices are one Cypher query each.")
    st.download_button("Download Neo4j bundle (CSV + Cypher)", neo4j_export.bundle(acc, tx, scores, thr), "mule_graph_neo4j.zip", "application/zip")
    st.code(neo4j_export.CYPHER, language="cypher")
    if neo4j_export.configured():
        if st.button("Push to Neo4j", type="primary"):
            with st.spinner("Writing to Neo4j…"):
                st.success(neo4j_export.push(acc, tx, scores, thr))
    else:
        T.note("Set NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in .env (Neo4j Desktop or a free AuraDB) to push directly.")


def _upload_mode(up, region: str) -> None:
    with st.spinner("Building the graph from your payments…"):
        U = _uploaded(up.getvalue(), region)
    T.note("No labels in uploaded data, so this uses a label-free score (fast pass-through, young accounts, shared devices, near-threshold amounts) "
           "and flags the top 2% of accounts.")
    T.cards([T.card("Accounts", f"{len(U['acc']):,}"), T.card("Payments", f"{len(U['tx']):,}"),
             T.card("Flagged", f"{int((U['scores'] >= U['thr']).sum())}"), T.card("Connected groups", f"{len(U['rings'])}", tone="amber")])
    if U["rings"]:
        i = st.selectbox("Group", range(len(U["rings"])), format_func=lambda i: f"G{i + 1} · {len(U['rings'][i])} accounts")
        T.fig(_ring_fig(U, U["rings"][i], f"G{i + 1}"), 460)
    top = U["f"].assign(score=U["scores"]).sort_values("score", ascending=False).head(50)
    top.insert(0, "account", U["acc"].set_index("account").loc[top.index, "label"])
    st.dataframe(top, width="stretch")

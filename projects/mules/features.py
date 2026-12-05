"""Turn transactions into a graph, and describe every account by how money flows through it."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

FEATURES = ["log_in", "log_out", "in_deg", "out_deg", "pass_through", "fast_forward", "median_hold_h", "near_threshold",
            "age_days", "device_shared", "pagerank", "clustering", "two_hop_sources", "active_span_days", "in_out_ratio_cp", "cash_out_share"]
US_BANDS = ((9000, 10000),)
CASH_KINDS = ("atm", "exchange")


def graph(txns: pd.DataFrame) -> nx.DiGraph:
    agg = txns.groupby(["src", "dst"]).agg(amount=("amount", "sum"), n=("amount", "size")).reset_index()
    g = nx.DiGraph()
    g.add_weighted_edges_from(agg[["src", "dst", "amount"]].itertuples(index=False), weight="amount")
    nx.set_edge_attributes(g, {(r.src, r.dst): int(r.n) for r in agg.itertuples()}, "n")
    return g


def hold_times(txns: pd.DataFrame) -> pd.DataFrame:
    """For each incoming payment: hours until the account next sends money (within 72h), and the share forwarded fast."""
    inc = txns[["dst", "ts", "amount"]].rename(columns={"dst": "account", "amount": "in_amt"}).sort_values("ts")
    out = txns[["src", "ts", "amount"]].rename(columns={"src": "account", "ts": "out_ts", "amount": "out_amt"}).sort_values("out_ts")
    m = pd.merge_asof(inc, out, left_on="ts", right_on="out_ts", by="account", direction="forward", tolerance=pd.Timedelta(hours=72))
    m["hold_h"] = (m["out_ts"] - m["ts"]).dt.total_seconds() / 3600
    m["fast"] = (m["hold_h"] <= 24) & (m["out_amt"] >= 0.5 * m["in_amt"])
    return m.groupby("account").agg(median_hold_h=("hold_h", "median"), fast_forward=("fast", "mean"))


def near(amount: pd.Series, bands=US_BANDS) -> pd.Series:
    """True for amounts just under a reporting / transfer limit (e.g. $9,000-9,999, or ₹90,000-99,999 under the UPI daily cap)."""
    out = pd.Series(False, index=amount.index)
    for lo, hi in bands:
        out |= (amount >= lo) & (amount < hi)
    return out


def build(accounts: pd.DataFrame, txns: pd.DataFrame, bands=US_BANDS) -> tuple[pd.DataFrame, nx.DiGraph]:
    g = graph(txns)
    a = accounts.set_index("account").copy()
    amt_in = txns.groupby("dst")["amount"].sum()
    amt_out = txns.groupby("src")["amount"].sum()
    f = pd.DataFrame(index=a.index)
    f["log_in"] = np.log1p(amt_in.reindex(f.index).fillna(0))
    f["log_out"] = np.log1p(amt_out.reindex(f.index).fillna(0))
    f["in_deg"] = pd.Series(dict(g.in_degree())).reindex(f.index).fillna(0)
    f["out_deg"] = pd.Series(dict(g.out_degree())).reindex(f.index).fillna(0)
    ai, ao = amt_in.reindex(f.index).fillna(0), amt_out.reindex(f.index).fillna(0)
    f["pass_through"] = (np.minimum(ai, ao) / np.maximum(np.maximum(ai, ao), 1)).fillna(0)
    ht = hold_times(txns)
    f["fast_forward"] = ht["fast_forward"].reindex(f.index).fillna(0)
    f["median_hold_h"] = ht["median_hold_h"].reindex(f.index).fillna(72).clip(0, 72)
    nt = txns.assign(near=near(txns["amount"], bands))
    f["near_threshold"] = (nt.groupby("dst")["near"].mean().reindex(f.index).fillna(0) + nt.groupby("src")["near"].mean().reindex(f.index).fillna(0)) / 2
    f["age_days"] = np.log1p(a["age_days"])
    f["device_shared"] = a.groupby("device")["kind"].transform("size").reindex(f.index).fillna(1) - 1
    f["pagerank"] = pd.Series(nx.pagerank(g, weight="amount", max_iter=200)).reindex(f.index).fillna(0) * len(g)
    f["clustering"] = pd.Series(nx.clustering(g.to_undirected())).reindex(f.index).fillna(0)
    preds = {n: set(g.predecessors(n)) for n in g}
    two_hop = {n: (len(set().union(*(preds.get(p, set()) for p in ps))) if ps else 0) for n, ps in preds.items()}
    f["two_hop_sources"] = pd.Series(two_hop).reindex(f.index).fillna(0)
    span = txns.melt(id_vars=["ts"], value_vars=["src", "dst"], value_name="account").groupby("account")["ts"].agg(lambda s: (s.max() - s.min()).total_seconds() / 86400)
    f["active_span_days"] = span.reindex(f.index).fillna(0)
    f["in_out_ratio_cp"] = np.log1p(f["in_deg"]) - np.log1p(f["out_deg"])
    cash_dst = txns["dst"].map(a["kind"]).isin(CASH_KINDS)
    f["cash_out_share"] = (txns[cash_dst].groupby("src")["amount"].sum().reindex(f.index).fillna(0) / np.maximum(ao, 1)).clip(0, 1)
    return f[FEATURES], g


def heuristic(f: pd.DataFrame) -> pd.Series:
    """Label-free score for uploaded data: fast pass-through by young, device-sharing accounts."""
    r = lambda s: s.rank(pct=True)  # noqa: E731
    return (0.3 * r(f["fast_forward"]) + 0.2 * r(f["pass_through"]) + 0.15 * r(-f["median_hold_h"]) + 0.15 * r(-f["age_days"])
            + 0.1 * r(f["device_shared"]) + 0.1 * r(f["near_threshold"])).rename("score")

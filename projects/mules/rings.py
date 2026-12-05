"""From flagged accounts to rings: connect flagged accounts that pay each other, and describe each ring's shape."""
from __future__ import annotations

import networkx as nx
import pandas as pd


def detect(g: nx.DiGraph, scores: pd.Series, threshold: float, min_size: int = 3) -> list[set]:
    flagged = set(scores.index[scores >= threshold])
    sub = g.subgraph(flagged)
    return sorted((c for c in nx.weakly_connected_components(sub) if len(c) >= min_size), key=len, reverse=True)


def describe(ring: set, g: nx.DiGraph, txns: pd.DataFrame, accounts: pd.DataFrame, f: pd.DataFrame) -> dict:
    sub = g.subgraph(ring)
    inflow_src = {u for v in ring for u in g.predecessors(v) if u not in ring}
    outflow_dst = {w for v in ring for w in g.successors(v) if w not in ring}
    t = txns[txns["src"].isin(ring) | txns["dst"].isin(ring)]
    internal = t[t["src"].isin(ring) & t["dst"].isin(ring)]["amount"].sum()
    inflow = t[~t["src"].isin(ring) & t["dst"].isin(ring)]["amount"].sum()
    try:
        has_cycle = len(nx.find_cycle(sub)) > 0
    except nx.NetworkXNoCycle:
        has_cycle = False
    longest = nx.dag_longest_path_length(sub) if not has_cycle and nx.is_directed_acyclic_graph(sub) else None
    kinds = accounts.set_index("account")["kind"]
    out_t = t[t["src"].isin(ring) & ~t["dst"].isin(ring)]
    cashed = out_t[out_t["dst"].map(kinds).isin(("atm", "exchange"))]["amount"].sum()
    atm_n = int((out_t["dst"].map(kinds) == "atm").sum())
    a = accounts.set_index("account").loc[list(ring)]
    if has_cycle:
        shape = "round-tripping cycle"
    elif longest is not None and longest >= 2 and atm_n > 0:
        shape = "layered L1→L2→L3, cash-out"
    elif longest is not None and longest >= 3 and len(inflow_src) <= 10:
        shape = "layering chain"
    else:
        shape = "fan-in → fan-out"
    truth = a["ring"][a["ring"] >= 0]
    return {
        "size": len(ring), "shape": shape, "victims / sources": len(inflow_src), "exits": len(outflow_dst),
        "money in": float(inflow), "moved inside": float(internal), "cashed out": float(cashed), "ATM withdrawals": atm_n, "median hold (h)": float(f.loc[list(ring), "median_hold_h"].median()),
        "shared devices": int(a["device"].duplicated(keep=False).sum()), "true mules": int(a["is_mule"].sum()),
        "matches ring": int(truth.mode().iloc[0]) if len(truth) else -1,
    }

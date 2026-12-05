"""Reproduce the headline numbers:  python -m projects.mules.bench --region india --seeds 11 12 13"""
from __future__ import annotations

import argparse

import pandas as pd

from projects.mules import features, models, rings, simulate


def run(region: str, seed: int, n_people: int = 3000, n_rings: int = 14) -> pd.DataFrame:
    L = simulate.LOCALES[region]
    acc, tx = simulate.simulate(simulate.SimParams(n_people=n_people, n_rings=n_rings, seed=seed, region=region))
    f, g = features.build(acc, tx, L.bands)
    tr, te = models.split(acc, seed)
    res = [models.txn_level(tx, acc, tr, seed, L.bands), models.graph_gbm(f, acc, tr, seed), models.gnn(f, tx, acc, tr, seed)]
    ev = pd.DataFrame([models.evaluate(r, acc, te) for r in res])
    ev["rings found"] = [len(rings.detect(g, r.scores, r.threshold)) for r in res]
    ev.insert(0, "seed", seed)
    ev.insert(0, "region", region)
    return ev


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", nargs="+", default=["india", "us"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 12, 13])
    a = ap.parse_args()
    out = pd.concat([run(r, s) for r in a.region for s in a.seeds], ignore_index=True)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    print()
    print(out.groupby(["region", "model"])[["PR-AUC", "precision", "recall", "F1", "rings caught"]].agg(["min", "max"]).round(2).to_string())

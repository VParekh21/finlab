"""Three detectors, compared on the same held-out accounts:

1. Transaction-level anomaly detection (IsolationForest on each payment alone): what many banks start with.
2. Graph features + gradient boosting: each account described by its flow pattern in the network.
3. GraphSAGE (PyTorch Geometric): a graph neural network that also learns from its neighbours' features,
   so an account that only looks a bit odd, but sits between other odd accounts, gets caught.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Result:
    name: str
    scores: pd.Series  # per account, 0-1
    threshold: float


def split(accounts: pd.DataFrame, seed: int = 0) -> tuple[pd.Index, pd.Index]:
    """Split by ring, not by account, so a model never sees members of a ring it's tested on."""
    a = accounts.set_index("account")
    rings = a.loc[a["ring"] >= 0, "ring"].unique()
    tr_r, te_r = train_test_split(rings, test_size=0.4, random_state=seed)
    legit = a.index[a["ring"] < 0]
    tr_l, te_l = train_test_split(legit, test_size=0.4, random_state=seed)
    tr = tr_l.append(a.index[a["ring"].isin(tr_r)])
    te = te_l.append(a.index[a["ring"].isin(te_r)])
    return tr, te


def _best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    qs = np.unique(np.quantile(s, np.linspace(0.80, 0.999, 120)))
    best = max(qs, key=lambda q: f1_score(y, s >= q, zero_division=0))
    return float(best)


def txn_level(txns: pd.DataFrame, accounts: pd.DataFrame, train: pd.Index, seed: int = 0, bands=((9000, 10000),)) -> Result:
    from projects.mules.features import near

    x = pd.DataFrame({"log_amt": np.log1p(txns["amount"]), "hour": txns["ts"].dt.hour + txns["ts"].dt.minute / 60,
                      "near": near(txns["amount"], bands).astype(float),
                      "round": (txns["amount"] % 100 == 0).astype(float)})
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(x)
    s = -iso.score_samples(x)
    s = (s - s.min()) / (s.max() - s.min())
    per = pd.concat([pd.Series(s, index=txns["dst"]), pd.Series(s, index=txns["src"])]).groupby(level=0).max()
    per = per.reindex(accounts["account"]).fillna(0)
    y = accounts.set_index("account")["is_mule"]
    return Result("Single transactions (IsolationForest)", per, _best_threshold(y.loc[train].to_numpy(), per.loc[train].to_numpy()))


def graph_gbm(f: pd.DataFrame, accounts: pd.DataFrame, train: pd.Index, seed: int = 0) -> Result:
    y = accounts.set_index("account")["is_mule"].reindex(f.index)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=seed)
    m.fit(f.loc[train], y.loc[train])
    s = pd.Series(m.predict_proba(f)[:, 1], index=f.index)
    return Result("Graph features + gradient boosting", s, _best_threshold(y.loc[train].to_numpy(), s.loc[train].to_numpy()))


def gnn(f: pd.DataFrame, txns: pd.DataFrame, accounts: pd.DataFrame, train: pd.Index, seed: int = 0, epochs: int = 300) -> Result:
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv

    torch.manual_seed(seed)
    idx = {a: i for i, a in enumerate(f.index)}
    x = torch.tensor(StandardScaler().fit_transform(f.to_numpy()), dtype=torch.float32)
    e = txns[["src", "dst"]].drop_duplicates()
    src = torch.tensor([idx[s] for s in e["src"]], dtype=torch.long)
    dst = torch.tensor([idx[d] for d in e["dst"]], dtype=torch.long)
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])  # both directions: inflow and outflow both matter
    y = torch.tensor(accounts.set_index("account")["is_mule"].reindex(f.index).to_numpy(), dtype=torch.long)
    mask = torch.zeros(len(f), dtype=torch.bool)
    mask[[idx[a] for a in train]] = True

    class Net(torch.nn.Module):
        def __init__(self, d: int, h: int = 64):
            super().__init__()
            self.c1, self.c2 = SAGEConv(d, h), SAGEConv(h, h)
            self.lin = torch.nn.Linear(h + d, 2)

        def forward(self, x, ei):
            h = F.relu(self.c1(x, ei))
            h = F.dropout(h, 0.2, self.training)
            h = F.relu(self.c2(h, ei))
            return self.lin(torch.cat([h, x], 1))

    net = Net(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
    pos = float(y[mask].sum())
    w = torch.tensor([1.0, (mask.sum().item() - pos) / max(pos, 1)])
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(x, edge_index)[mask], y[mask], weight=w)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.softmax(net(x, edge_index), 1)[:, 1].numpy()
    s = pd.Series(p, index=f.index)
    yt = y.numpy()
    return Result("GraphSAGE GNN (PyTorch Geometric)", s, _best_threshold(yt[mask.numpy()], p[mask.numpy()]))


def evaluate(r: Result, accounts: pd.DataFrame, test: pd.Index) -> dict:
    a = accounts.set_index("account")
    y = a.loc[test, "is_mule"].to_numpy()
    s = r.scores.reindex(test).fillna(0).to_numpy()
    flag = s >= r.threshold
    rings = a.loc[test]
    rings = rings[rings["ring"] >= 0]
    flagged = pd.Series(flag, index=test)
    caught = [flagged.loc[g.index].mean() >= 0.5 for _, g in rings.groupby("ring")]
    return {"model": r.name, "PR-AUC": average_precision_score(y, s), "precision": precision_score(y, flag, zero_division=0),
            "recall": recall_score(y, flag, zero_division=0), "F1": f1_score(y, flag, zero_division=0),
            "rings caught": float(np.mean(caught)) if caught else np.nan, "flagged": int(flag.sum())}


def breakdown(results: list[Result], accounts: pd.DataFrame, test: pd.Index, ring_types: tuple, layered: bool) -> pd.DataFrame:
    """Share of held-out mules each model catches, by ring type and (India) by layer L1/L2/L3."""
    from projects.mules.simulate import _layers

    a = accounts.set_index("account").loc[test]
    a = a[a["ring"] >= 0].copy()
    a["ring type"] = a["ring"].map(lambda r: ring_types[int(r) % len(ring_types)])
    if layered:
        pos = {}
        for r, members in accounts[accounts["ring"] >= 0].groupby("ring")["account"]:
            for name, grp in zip(("L1 · receives from victims", "L2 · passes on", "L3 · cashes out"), _layers(sorted(members))):
                pos.update({m: name for m in grp})
        a["layer"] = a.index.map(pos)
    for r in results:
        a[r.name] = (r.scores.reindex(a.index).fillna(0) >= r.threshold).astype(float)
    cols = [r.name for r in results]
    parts = [a.groupby("ring type")[cols].mean().assign(mules=a.groupby("ring type").size())]
    if layered:
        parts.append(a.groupby("layer")[cols].mean().assign(mules=a.groupby("layer").size()))
    return pd.concat(parts)

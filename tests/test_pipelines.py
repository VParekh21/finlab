from datetime import date

import pandas as pd

from projects.inflation import index, receipts
from projects.mules import features, models, simulate
from projects.stress import language, score

RECEIPT = """GREENLEAF MARKET
123 MAIN ST
03/14/2026 14:32
WHOLE MILK 1GAL 3.89
SOURDOUGH BREAD 2 @ 4.59 9.18
ORANGE JUICE 520Z 4.99
SUBTOTAL 18.06
TOTAL 18.06
VISA **** 4821"""


def test_receipt_parse():
    p = receipts.parse(RECEIPT)
    assert p["date"] == date(2026, 3, 14)
    assert [i["name"] for i in p["items"]] == ["Whole Milk", "Sourdough Bread", "Orange Juice"]
    assert p["items"][1]["qty"] == 2 and p["items"][1]["unit_price"] == 4.59
    assert p["total"] == 18.06 == p["items_total"]


def test_index_tracks_known_inflation():
    rows = []
    for m in range(25):
        d = pd.Timestamp("2024-01-01") + pd.DateOffset(months=m)
        rows.append({"date": d.date(), "name": "Milk", "unit_price": 4 * 1.10 ** (m / 12), "total": 4.0, "category": "Dairy"})
        rows.append({"date": d.date(), "name": "Bread", "unit_price": 3.0, "total": 4.0, "category": "Cereals & bakery"})
    items = pd.DataFrame(rows)
    idx = index.chained_index(index.monthly_prices(items), index.weights(items))
    # half the spend inflates 10%/yr, half 0% -> geometric blend ~4.88%/yr
    assert abs(index.yoy(idx).iloc[-1] - (1.10 ** 0.5 - 1)) < 0.002


def test_graph_beats_single_transactions():
    acc, tx = simulate.simulate(simulate.SimParams(n_people=1200, n_rings=9, seed=4))
    f, _ = features.build(acc, tx)
    tr, te = models.split(acc, 4)
    base = models.evaluate(models.txn_level(tx, acc, tr), acc, te)
    graph = models.evaluate(models.graph_gbm(f, acc, tr), acc, te)
    assert graph["PR-AUC"] > base["PR-AUC"]


def test_stress_text_only():
    segs = language.split_transcript("We delivered record revenue and strong growth. " * 12 +
                                     "Operator, we will now take questions. Um, it's hard to say, maybe, uh, there could be headwinds, we believe, I think. " * 6)
    texts = [s["text"] for s in segs]
    tn = pd.DataFrame([{"positive": 0.3, "negative": 0.2, "neutral": 0.5}] * len(texts))
    d = score.segments(pd.concat([pd.DataFrame(segs), tn, language.text_features(texts)], axis=1))
    s = score.call_summary(d, language.qa_start(texts))
    assert s["stress_qa"] > s["stress_prepared"]


def test_india_upi_rings():
    L = simulate.INDIA
    acc, tx = simulate.simulate(simulate.SimParams(n_people=1200, n_rings=9, seed=4, region="india"))
    kinds = acc.set_index("account")["kind"]
    fraud = tx[tx["fraud"] == 1]
    p2p = fraud[fraud["dst"].map(kinds) == "person"]
    assert p2p["amount"].max() < 100000  # every person-to-person UPI payment respects the ₹1 lakh limit
    assert (fraud["dst"].map(kinds) == "atm").any()  # Layer 3 cashes out at ATMs
    assert features.near(fraud["amount"], L.bands).mean() > 5 * features.near(tx.loc[tx["fraud"] == 0, "amount"], L.bands).mean()
    f, _ = features.build(acc, tx, L.bands)
    tr, te = models.split(acc, 4)
    base = models.evaluate(models.txn_level(tx, acc, tr, 0, L.bands), acc, te)
    graph = models.evaluate(models.graph_gbm(f, acc, tr), acc, te)
    assert graph["PR-AUC"] > base["PR-AUC"]

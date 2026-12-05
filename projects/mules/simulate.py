"""A synthetic payments network with money-mule rings hidden inside it.

Real labelled mule data is locked inside banks, so the standard research approach (e.g. IBM's AMLSim) is a
simulator: a normal economy (salaries, shopping, rent, friends paying friends, small traders) plus rings that
follow the typologies regulators describe. Two regions:

**US (card / ACH scale, $10k reporting threshold)**
  - fan-in / fan-out: many scam victims pay a few mules, who forward almost everything within hours
  - layering chains: money hops through 4-8 accounts to hide its origin
  - round-tripping: money cycles through the ring

**India (UPI scale: ₹1 lakh/day P2P limit, PAN needed for ₹50,000+ cash)**
  - layered L1 → L2 → L3 (I4C's "Layer 1/2/3" mule accounts): victims pay Layer-1 accounts, which pass money on within
    minutes to Layer 2, then Layer 3, which cashes out at ATMs (₹10,000 at a time) and through P2P crypto sellers
  - task / investment scam: each victim pays rising amounts (₹1k, ₹5k, ₹20k, ₹50k…) over days, to rotating accounts
  - "digital arrest": a few victims, frightened into paying ₹90,000–₹99,999 UPI transfers (just under the daily limit)
    several days in a row, into a chain that ends in cash and crypto

Mules tend to be new accounts, share devices, and keep amounts under limits. Busy small traders, remitters, bill
splitters and families sharing a phone are included on purpose: they look like mules to a naive rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Locale:
    key: str
    label: str
    cur: str
    bands: tuple  # "just under a limit" amount bands, (lo, hi)
    ring_types: tuple
    salary: tuple = (8.3, .35)  # lognormal (mu, sigma), per month
    recruit_salary: float = 8.0
    shop: tuple = (3.4, .9)
    mule_shop: tuple = (3.2, .8)
    rent: tuple = (1500, 300)  # normal (mean, sd)
    friend: tuple = (4.2, .8)
    crypto: tuple = (6.0, 1.0)
    high: tuple = (9.8, .4)
    split: tuple = (20, 400)
    large: tuple = (8000, 12000)  # occasional legit payments near the limit
    trader: tuple = (4.5, .7)
    n_atms: int = 0
    atm_legit: tuple = (0, 0)
    victim_small: tuple = (200, 2500)
    victim_near: tuple = (9000, 9990)
    exit_amt: tuple = (3000, 9900)
    chain_amt: tuple = (1500, 9900)
    cycle_inject: tuple = (500, 4000)
    cycle_amt: float = 9500.0


US = Locale("us", "United States · $", "$", ((9000, 10000),), ("fan", "chain", "cycle"))
INDIA = Locale(
    "india", "India · UPI · ₹", "₹", ((90000, 100000), (45000, 50000)), ("layered", "task", "arrest"),
    salary=(10.6, .45), recruit_salary=10.1, shop=(5.6, 1.0), mule_shop=(5.3, .9), rent=(22000, 7000), friend=(6.3, .9),
    crypto=(9.2, .9), high=(12.1, .4), split=(150, 2500), large=(90000, 110000), trader=(6.0, .8),
    n_atms=25, atm_legit=(500, 10000), victim_small=(1000, 25000), victim_near=(90000, 99999), exit_amt=(40000, 99999),
)
LOCALES = {"india": INDIA, "us": US}


@dataclass
class SimParams:
    n_people: int = 3000
    n_merchants: int = 150
    n_employers: int = 40
    n_traders: int = 40
    n_rings: int = 14
    days: int = 60
    seed: int = 11
    region: str = "us"


def simulate(p: SimParams = SimParams()) -> tuple[pd.DataFrame, pd.DataFrame]:
    L = LOCALES[p.region]
    rng = np.random.default_rng(p.seed)
    start = pd.Timestamp("2026-09-01")
    acc = []
    nid = 0

    def new(kind, n, age=(200, 4000)):
        nonlocal nid
        ids = list(range(nid, nid + n))
        for i in ids:
            acc.append({"account": i, "kind": kind, "age_days": int(rng.integers(*age)), "device": f"d{i}", "is_mule": 0, "ring": -1, "role": kind})
        nid += n
        return ids

    def ln(par):
        return float(rng.lognormal(*par))

    people, merchants, employers = new("person", p.n_people), new("merchant", p.n_merchants), new("employer", p.n_employers)
    for pp in rng.choice(people, size=int(0.08 * len(people)), replace=False):  # legit brand-new accounts
        acc[int(pp)]["age_days"] = int(rng.integers(3, 120))
    for k in range(int(0.12 * len(people))):  # families sharing a phone / laptop
        fam = rng.choice(people, size=int(rng.integers(2, 4)), replace=False)
        for pp in fam:
            acc[int(pp)]["device"] = f"family{k}"
    traders = new("trader", p.n_traders, (60, 3000))
    exits = new("exchange", 6, (500, 3000))  # crypto exchanges / P2P sellers (legit businesses that mules also use)
    atms = new("atm", L.n_atms, (1000, 5000)) if L.n_atms else []
    tx: list[tuple] = []

    def t(day, hour=None):
        h = rng.uniform(7, 23) if hour is None else hour
        return start + pd.Timedelta(days=float(day)) + pd.Timedelta(hours=float(h))

    # salaries
    employer_of = rng.choice(employers, size=len(people))
    salary = rng.lognormal(*L.salary, size=len(people))
    for i, pp in enumerate(people):
        for m in range(p.days // 30 + 1):
            d = m * 30 + 1
            if d < p.days:
                tx.append((employer_of[i], pp, round(salary[i], 2), t(d, 9), 0))
    # shopping, rent, friends
    landlords = rng.choice(people, size=len(people) // 10, replace=False)
    friends = {pp: rng.choice(people, size=int(rng.integers(2, 7)), replace=False) for pp in people}
    for pp in people:
        for _ in range(int(rng.integers(12, 50))):
            tx.append((pp, int(rng.choice(merchants)), round(ln(L.shop), 2), t(rng.uniform(0, p.days)), 0))
        if rng.random() < 0.55:
            ll = int(rng.choice(landlords))
            for m in range(p.days // 30 + 1):
                if m * 30 + 3 < p.days and ll != pp:
                    tx.append((pp, ll, round(float(rng.normal(*L.rent)), 2), t(m * 30 + 3), 0))
        for _ in range(int(rng.integers(0, 6))):
            f = int(rng.choice(friends[pp]))
            if f != pp:
                tx.append((pp, f, round(ln(L.friend), 2), t(rng.uniform(0, p.days)), 0))
        if rng.random() < 0.04:  # a few legit crypto buyers
            tx.append((pp, int(rng.choice(exits)), round(ln(L.crypto), 2), t(rng.uniform(0, p.days)), 0))
        if atms and rng.random() < 0.6:  # ordinary people take out cash too
            for _ in range(int(rng.integers(1, 5))):
                tx.append((pp, int(rng.choice(atms)), float(round(rng.uniform(*L.atm_legit), -2)), t(rng.uniform(0, p.days)), 0))
    # high earners: big salaries, big transfers to brokerages/exchanges and family
    for pp in rng.choice(people, size=int(0.05 * len(people)), replace=False):
        for m in range(p.days // 30 + 1):
            if m * 30 + 1 < p.days:
                amt = round(ln(L.high), 2)
                tx.append((int(rng.choice(employers)), int(pp), amt, t(m * 30 + 1, 9), 0))
                tx.append((int(pp), int(rng.choice(exits)), round(amt * rng.uniform(.3, .6), 2), t(m * 30 + rng.uniform(1, 4)), 0))
                tx.append((int(pp), int(rng.choice(people)), round(amt * rng.uniform(.05, .2), 2), t(m * 30 + rng.uniform(1, 10)), 0))
    # remitters: get paid, forward most of it to family within hours (legit, but looks like a mule)
    for pp in rng.choice(people, size=int(0.07 * len(people)), replace=False):
        fam = rng.choice(people, size=int(rng.integers(1, 3)), replace=False)
        for m in range(p.days // 30 + 1):
            d = m * 30 + 1
            if d < p.days:
                tx.append((int(pp), int(rng.choice(fam)), round(salary[int(pp)] * rng.uniform(.5, .85), 2), t(d, rng.uniform(10, 20)), 0))
    # bill splitters: friends pay one person back, who pays the restaurant/landlord right away
    for pp in rng.choice(people, size=int(0.05 * len(people)), replace=False):
        for _ in range(int(rng.integers(2, 6))):
            d = rng.uniform(0, p.days - 1)
            tot = 0.0
            for f in rng.choice(people, size=int(rng.integers(2, 6)), replace=False):
                a = round(float(rng.uniform(*L.split)), 2)
                tot += a
                tx.append((int(f), int(pp), a, t(d, 12), 0))
            tx.append((int(pp), int(rng.choice(merchants)), round(tot * 1.1, 2), t(d, rng.uniform(13, 20)), 0))
    # occasional large legit payments near the limit (cars, school fees, gold, deposits)
    for pp in rng.choice(people, size=int(0.03 * len(people)), replace=False):
        tx.append((int(pp), int(rng.choice(merchants)), round(float(rng.uniform(*L.large)), 2), t(rng.uniform(0, p.days)), 0))
    # busy small traders (kirana stores, tutors): many customers in, suppliers out (pass-through, but slower and steady)
    for tr in traders:
        custs = rng.choice(people, size=int(rng.integers(30, 90)), replace=False)
        sup = rng.choice(merchants, size=3, replace=False)
        total = 0.0
        for c in custs:
            for _ in range(int(rng.integers(1, 3))):
                a = round(ln(L.trader), 2)
                total += a
                tx.append((int(c), tr, a, t(rng.uniform(0, p.days)), 0))
        for d in range(3, p.days, 7):
            tx.append((tr, int(rng.choice(sup)), round(total / (p.days / 7) * rng.uniform(0.6, 0.9), 2), t(d, 15), 0))

    # mule rings
    for r in range(p.n_rings):
        kind = L.ring_types[r % len(L.ring_types)]
        size = int(rng.integers(5, 13))
        devices = [f"ring{r}-{k}" for k in range(int(rng.integers(1, 4)))]
        mules = new("person", size, (3, 120))
        for m in mules:
            a = acc[m]
            a.update(is_mule=1, ring=r, role="mule")
            if rng.random() < 0.5:
                a["device"] = str(rng.choice(devices))
            if rng.random() < 0.6:  # recruited through a "job ad": an older, ordinary account with a normal life
                a["age_days"] = int(rng.integers(200, 3000))
                emp = int(rng.choice(employers))
                for mm in range(p.days // 30 + 1):
                    if mm * 30 + 1 < p.days:
                        tx.append((emp, m, round(float(rng.lognormal(L.recruit_salary, .3)), 2), t(mm * 30 + 1, 9), 0))
                for _ in range(int(rng.integers(12, 50))):
                    tx.append((m, int(rng.choice(merchants)), round(ln(L.shop), 2), t(rng.uniform(0, p.days)), 0))
                for f in rng.choice(people, size=int(rng.integers(0, 5)), replace=False):
                    tx.append((m, int(f), round(ln(L.friend), 2), t(rng.uniform(0, p.days)), 0))
        d0 = rng.uniform(5, p.days - 15)
        victims = rng.choice(people, size=int(rng.integers(15, 45)), replace=False)
        exit_ = int(rng.choice(exits))
        if kind in ("fan", "chain", "cycle"):
            _ring_us(kind, mules, victims, exit_, d0, size, L, rng, t, tx)
        else:
            victims = _ring_india(kind, mules, victims, exit_, exits, atms, d0, L, rng, t, tx)
        # mules also look a bit normal (a little shopping) so they can't be spotted by "no shopping"
        for m in mules:
            for _ in range(int(rng.integers(0, 15))):
                tx.append((m, int(rng.choice(merchants)), round(ln(L.mule_shop), 2), t(rng.uniform(0, p.days)), 0))
        for v in victims:
            acc[int(v)]["role"] = "victim" if acc[int(v)]["role"] == "person" else acc[int(v)]["role"]

    accounts = pd.DataFrame(acc)
    txns = pd.DataFrame(tx, columns=["src", "dst", "amount", "ts", "fraud"])
    txns = txns[txns["src"] != txns["dst"]].sort_values("ts").reset_index(drop=True)
    txns["src"], txns["dst"] = txns["src"].astype(int), txns["dst"].astype(int)
    return accounts, txns


def _ring_us(kind, mules, victims, exit_, d0, size, L, rng, t, tx) -> None:
    if kind == "fan":
        l1, l2 = mules[: max(2, size - 3)], mules[max(2, size - 3):]
        for v in victims:
            m = int(rng.choice(l1))
            amt = round(float(rng.choice([rng.uniform(*L.victim_small), rng.uniform(*L.victim_near)], p=[.85, .15])), 2)
            ts = t(d0 + rng.uniform(0, 8))
            tx.append((int(v), m, amt, ts, 1))
            fwd_ts = ts + pd.Timedelta(hours=float(rng.choice([rng.uniform(0.3, 10), rng.uniform(20, 60)], p=[.6, .4])))
            tx.append((m, int(rng.choice(l2)), round(amt * rng.uniform(.7, .97), 2), fwd_ts, 1))
        for c in l2:
            for k in range(int(rng.integers(2, 6))):
                tx.append((c, exit_, round(float(rng.uniform(*L.exit_amt)), 2), t(d0 + 2 + k * 1.5), 1))
    elif kind == "chain":
        for k in range(int(rng.integers(4, 9))):
            v = int(rng.choice(victims))
            amt = round(float(rng.uniform(*L.chain_amt)), 2)
            ts = t(d0 + k)
            tx.append((v, mules[0], amt, ts, 1))
            for a, b in zip(mules[:-1], mules[1:]):
                ts = ts + pd.Timedelta(hours=float(rng.uniform(0.5, 30)))
                amt = round(amt * rng.uniform(.9, .99), 2)
                tx.append((a, b, amt, ts, 1))
            tx.append((mules[-1], exit_, round(amt * .98, 2), ts + pd.Timedelta(hours=2), 1))
    else:  # cycle: inject, round-trip a few times, cash out
        for v in victims[:12]:
            tx.append((int(v), mules[0], round(float(rng.uniform(*L.cycle_inject)), 2), t(d0 + rng.uniform(0, 3)), 1))
        amt = L.cycle_amt
        ts = t(d0 + 3)
        for _ in range(int(rng.integers(2, 5))):
            for a, b in zip(mules, mules[1:] + mules[:1]):
                ts = ts + pd.Timedelta(hours=float(rng.uniform(0.5, 6)))
                tx.append((a, b, round(amt * rng.uniform(.97, 1.0), 2), ts, 1))
        tx.append((mules[-1], exit_, round(amt * .9, 2), ts + pd.Timedelta(hours=3), 1))


def _layers(mules: list) -> tuple[list, list, list]:
    n = len(mules)
    a = max(2, n // 2)
    b = max(1, (n - a) // 2)
    return mules[:a], mules[a:a + b], mules[a + b:] or mules[-1:]


def _cash_out(acct, total, d, exits, atms, rng, t, tx) -> None:
    """Layer 3 empties the account: ATM withdrawals of ₹10,000 (sometimes ₹5k/₹20k) plus P2P crypto sales."""
    left = total * rng.uniform(.85, .98)
    crypto = left * rng.uniform(.3, .7)
    cash = left - crypto
    k = 0
    while crypto > 1000:
        a = min(crypto, float(rng.uniform(40000, 99999)))
        tx.append((acct, int(rng.choice(exits)), round(a, 2), t(d + k * rng.uniform(.2, 1.0)), 1))
        crypto -= a
        k += 1
    k = 0
    while cash > 2000 and k < 40:
        a = float(rng.choice([10000, 10000, 10000, 5000, 20000]))
        tx.append((acct, int(rng.choice(atms)), a, t(d + k * rng.uniform(.05, .4), rng.uniform(0, 23.9)), 1))
        cash -= a
        k += 1


def _ring_india(kind, mules, victims, exit_, exits, atms, d0, L, rng, t, tx) -> np.ndarray:
    l1, l2, l3 = _layers(mules)
    hop = lambda: pd.Timedelta(hours=float(rng.choice([rng.uniform(.05, 3), rng.uniform(10, 40)], p=[.7, .3])))  # noqa: E731
    into_l3 = {c: 0.0 for c in l3}
    last = {c: d0 for c in l3}

    def pass_on(m, amt, ts):  # L1 -> L2 -> L3, a few % kept as the mule's cut at each hop
        b = int(rng.choice(l2))
        ts2 = ts + hop()
        a2 = round(amt * rng.uniform(.9, .98), 2)
        tx.append((m, b, a2, ts2, 1))
        c = int(rng.choice(l3))
        ts3 = ts2 + hop()
        a3 = round(a2 * rng.uniform(.9, .98), 2)
        tx.append((b, c, a3, ts3, 1))
        into_l3[c] += a3
        last[c] = max(last[c], (ts3 - pd.Timestamp("2026-09-01")).total_seconds() / 86400)

    if kind == "layered":
        for v in victims:
            amt = round(float(rng.choice([rng.uniform(*L.victim_small), rng.uniform(*L.victim_near)], p=[.85, .15])), 2)
            ts = t(d0 + rng.uniform(0, 8))
            m = int(rng.choice(l1))
            tx.append((int(v), m, amt, ts, 1))
            pass_on(m, amt, ts)
    elif kind == "task":  # "earn by liking videos / investing": small first payments, then bigger ones
        victims = victims[: max(8, len(victims) // 2)]
        for v in victims:
            day = d0 + rng.uniform(0, 4)
            for step in (1000, 5000, 20000, 49000)[: int(rng.integers(2, 5))]:
                amt = round(step * rng.uniform(.8, 1.02), 2)
                ts = t(day)
                m = int(rng.choice(l1))
                tx.append((int(v), m, amt, ts, 1))
                pass_on(m, amt, ts)
                day += rng.uniform(.5, 2.5)
    else:  # "digital arrest": a few frightened victims pay just under the UPI daily limit, day after day
        victims = victims[: int(rng.integers(2, 5))]
        for v in victims:
            day = d0 + rng.uniform(0, 2)
            for _ in range(int(rng.integers(3, 8))):
                amt = round(float(rng.uniform(*L.victim_near)), 2)
                ts = t(day, rng.uniform(9, 18))
                m = int(rng.choice(l1))
                tx.append((int(v), m, amt, ts, 1))
                pass_on(m, amt, ts)
                day += 1 + rng.uniform(0, .3)
    for c in l3:
        if into_l3[c] > 0:
            _cash_out(c, into_l3[c], last[c] + rng.uniform(.05, .5), exits, atms, rng, t, tx)
    return victims

"""Neo4j: export the network as CSV + Cypher, or push it straight to a database (NEO4J_URI)."""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from core.config import env

CYPHER = """// Load (put the CSVs in Neo4j's import folder first)
CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE;
LOAD CSV WITH HEADERS FROM 'file:///accounts.csv' AS r
MERGE (a:Account {id: toInteger(r.account)})
SET a.kind = r.kind, a.score = toFloat(r.score), a.flagged = r.flagged = 'True', a.age_days = toInteger(r.age_days), a.device = r.device;
LOAD CSV WITH HEADERS FROM 'file:///payments.csv' AS r
MATCH (s:Account {id: toInteger(r.src)}), (d:Account {id: toInteger(r.dst)})
CREATE (s)-[:PAID {amount: toFloat(r.amount), ts: datetime(replace(r.ts, ' ', 'T'))}]->(d);

// Money that comes back to where it started within 2-6 hops (round-tripping)
MATCH p = (a:Account)-[:PAID*2..6]->(a) WHERE a.flagged RETURN p LIMIT 25;

// Fast pass-through: received, then sent on within 24 hours
MATCH (v)-[i:PAID]->(m:Account)-[o:PAID]->(n)
WHERE o.ts > i.ts AND o.ts < i.ts + duration('PT24H') AND o.amount >= 0.8 * i.amount
RETURN m.id, count(*) AS hops, sum(o.amount) AS forwarded ORDER BY hops DESC LIMIT 25;

// Accounts that share a device
MATCH (a:Account), (b:Account) WHERE a.device = b.device AND a.id < b.id RETURN a.device, collect(a.id) + collect(b.id) LIMIT 25;
"""


def bundle(accounts: pd.DataFrame, txns: pd.DataFrame, scores: pd.Series, threshold: float) -> bytes:
    a = accounts.copy()
    a["score"] = a["account"].map(scores).fillna(0).round(4)
    a["flagged"] = a["score"] >= threshold
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("accounts.csv", a[["account", "kind", "age_days", "device", "score", "flagged"]].to_csv(index=False))
        z.writestr("payments.csv", txns[["src", "dst", "amount", "ts"]].to_csv(index=False))
        z.writestr("load_and_query.cypher", CYPHER)
    return buf.getvalue()


def configured() -> bool:
    return bool(env("NEO4J_URI"))


def push(accounts: pd.DataFrame, txns: pd.DataFrame, scores: pd.Series, threshold: float) -> str:
    from neo4j import GraphDatabase

    drv = GraphDatabase.driver(env("NEO4J_URI"), auth=(env("NEO4J_USER", "neo4j"), env("NEO4J_PASSWORD")))
    a = accounts.assign(score=accounts["account"].map(scores).fillna(0), flagged=lambda d: d["score"] >= threshold)
    with drv.session() as s:
        s.run("CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE")
        rows = a[["account", "kind", "age_days", "device", "score", "flagged"]].to_dict("records")
        for i in range(0, len(rows), 2000):
            s.run("UNWIND $rows AS r MERGE (x:Account {id: r.account}) SET x += {kind: r.kind, age_days: r.age_days, device: r.device, score: r.score, flagged: r.flagged}",
                  rows=rows[i:i + 2000])
        e = txns.assign(ts=txns["ts"].astype(str))[["src", "dst", "amount", "ts"]].to_dict("records")
        for i in range(0, len(e), 5000):
            s.run("UNWIND $rows AS r MATCH (a:Account {id: r.src}), (b:Account {id: r.dst}) CREATE (a)-[:PAID {amount: r.amount, ts: r.ts}]->(b)",
                  rows=e[i:i + 5000])
    drv.close()
    return f"Pushed {len(rows):,} accounts and {len(e):,} payments."

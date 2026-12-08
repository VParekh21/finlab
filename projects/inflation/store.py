"""Receipts and line items, kept in SQLite (see core.db.visitor_engine)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import text

from core import db

def E():
    return db.visitor_engine("inflation", url_env="INFLATION_DATABASE_URL")


COLS = ["receipt_id", "date", "store", "raw", "name", "category", "qty", "unit_price", "total", "source"]


def items() -> pd.DataFrame:
    try:
        df = pd.read_sql("SELECT * FROM items", E())
    except Exception:
        return pd.DataFrame(columns=COLS)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def add_receipt(date, store: str, rows: list[dict], source: str) -> str:
    rid = f"{source[:1]}{datetime.now().strftime('%y%m%d%H%M%S%f')}"
    df = pd.DataFrame([{"receipt_id": rid, "date": str(date), "store": store, "source": source,
                        **{k: r.get(k) for k in ["raw", "name", "category", "qty", "unit_price", "total"]}} for r in rows])
    df[COLS].to_sql("items", E(), if_exists="append", index=False)
    return rid


def replace_all(df: pd.DataFrame) -> None:
    df = df.copy()
    df["date"] = df["date"].astype(str)
    df[COLS].to_sql("items", E(), if_exists="replace", index=False)


def clear(source: str | None = None) -> None:
    with E().begin() as c:
        try:
            if source:
                c.execute(text("DELETE FROM items WHERE source = :s"), {"s": source})
            else:
                c.execute(text("DELETE FROM items"))
        except Exception:
            pass

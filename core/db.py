"""SQL storage. SQLite by default; set DATABASE_URL (postgresql+psycopg://…) to use PostgreSQL."""
from __future__ import annotations

from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from .config import DATA, env


@lru_cache(maxsize=8)
def engine(name: str = "finlab", url_env: str = "DATABASE_URL") -> Engine:
    url = env(url_env)
    if url:
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://"):]
        return create_engine(url, pool_pre_ping=True)
    return create_engine(f"sqlite:///{DATA / (name + '.db')}")


def kind(e: Engine) -> str:
    return "PostgreSQL" if e.dialect.name.startswith("postgres") else "SQLite"

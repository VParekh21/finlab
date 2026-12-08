"""SQL storage. SQLite by default; set DATABASE_URL (postgresql+psycopg://…) to use PostgreSQL."""
from __future__ import annotations

from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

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


def visitor_engine(name: str, url_env: str = "DATABASE_URL") -> Engine:
    """Storage for what a person types or uploads.

    On a shared host every visitor gets a private in-memory database that disappears with their session, so nobody
    sees anyone else's receipts or history. Set FINLAB_PERSONAL=1 on your own computer to keep it on disk.
    """
    if env("FINLAB_PERSONAL") == "1":
        return engine(name, url_env)
    import streamlit as st

    key = f"_db_{name}"
    if key not in st.session_state:
        st.session_state[key] = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return st.session_state[key]


def kind(e: Engine) -> str:
    return "PostgreSQL" if e.dialect.name.startswith("postgres") else "SQLite"

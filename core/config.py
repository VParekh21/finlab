"""Paths and settings. Everything configurable lives in .env (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA = Path(os.getenv("FINLAB_DATA_DIR", ROOT / "data"))
CACHE = DATA / "cache"
DATA.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# Running on Streamlit Community Cloud (repo mounted under /mount/src), or FINLAB_CLOUD=1 to test the same limits locally.
CLOUD = str(ROOT).startswith("/mount/src") or env("FINLAB_CLOUD") == "1"


# SEC asks every automated client to identify itself with a name and a contact address.
# Put your own in .env as SEC_USER_AGENT="Your Name your@email.com".
SEC_USER_AGENT = env("SEC_USER_AGENT", "FinLab research app (personal project)")

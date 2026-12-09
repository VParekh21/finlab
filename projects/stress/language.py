"""What they say: FinBERT tone per segment, plus hedging and filler-word density.

Hedging words follow the spirit of the Loughran-McDonald 'uncertainty' list used in finance research.
"""
from __future__ import annotations

import re

import pandas as pd

from core.config import CLOUD
from core.heavy import one_at_a_time

HEDGES = ["approximately", "around", "roughly", "maybe", "perhaps", "possibly", "probably", "might", "could", "may", "uncertain",
          "uncertainty", "unclear", "depend", "depends", "depending", "believe", "hope", "hopefully", "somewhat", "relatively", "fairly",
          "sort of", "kind of", "i think", "we think", "we believe", "not sure", "difficult to", "hard to say", "too early", "time will tell",
          "headwind", "headwinds", "challenging", "volatile", "volatility", "cautious", "cautiously", "risk", "risks", "fluctuat", "tentative",
          "preliminary", "assume", "assumption", "anticipate", "expect", "expectations", "visibility", "lumpy", "soft", "softer", "pressure"]
FILLERS = ["um", "uh", "er", "ah", "you know", "i mean", "like i said", "let me", "so, ", "basically", "actually", "honestly", "look,"]
NEG = ["decline", "declined", "decrease", "loss", "losses", "weak", "weaker", "miss", "missed", "lower", "down", "impairment", "challenging",
       "difficult", "headwind", "pressure", "slowdown", "delay", "delayed", "shortfall", "disappoint", "restructuring", "layoff", "litigation"]
POS = ["growth", "grew", "record", "strong", "stronger", "beat", "exceeded", "increase", "improved", "momentum", "robust", "expanding", "outperform"]


def _count(text: str, terms: list[str]) -> int:
    t = " " + text.lower() + " "
    n = 0
    for w in terms:
        n += len(re.findall(r"(?<![a-z])" + re.escape(w), t))
    return n


@one_at_a_time
def _finbert():
    from transformers import pipeline

    return pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True, max_length=256,
                    device="cpu" if CLOUD else None)


def tone(texts: list[str]) -> tuple[pd.DataFrame, str]:
    """FinBERT probabilities per text; falls back to a word-list score if the model can't be loaded."""
    try:
        res = _finbert()(texts, batch_size=16)
        rows = [{d["label"].lower(): d["score"] for d in r} for r in res]
        return pd.DataFrame(rows)[["positive", "negative", "neutral"]], "FinBERT"
    except Exception:
        rows = []
        for t in texts:
            p, n = _count(t, POS), _count(t, NEG)
            tot = p + n + 3
            rows.append({"positive": p / tot, "negative": n / tot, "neutral": 3 / tot})
        return pd.DataFrame(rows), "word list (FinBERT unavailable)"


def text_features(texts: list[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        w = max(1, len(t.split()))
        rows.append({"words": w, "hedges_per_100w": 100 * _count(t, HEDGES) / w, "fillers_per_100w": 100 * _count(t, FILLERS) / w})
    return pd.DataFrame(rows)


QA_MARKERS = re.compile(r"question[- ]and[- ]answer|first question|open (it|the line)s? (up )?for questions|take (your |some )?questions|"
                        r"operator[,:]? (we|please)|q\s*&\s*a", re.I)


def qa_start(texts: list[str]) -> int | None:
    for i, t in enumerate(texts):
        if QA_MARKERS.search(t):
            return i
    return None


def split_transcript(text: str) -> list[dict]:
    """For pasted transcripts: sentence-ish chunks of ~40 words, no timestamps."""
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    chunks, cur = [], []
    for s in sents:
        cur.append(s)
        if sum(len(x.split()) for x in cur) >= 40:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return [{"start": float(i), "end": float(i + 1), "text": c} for i, c in enumerate(chunks)]

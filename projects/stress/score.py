"""Combine voice and language signals into one 0-100 stress score.

Each signal is mapped onto 0-1 between a 'calm' and a 'stressed' reference level, then weighted.
The reference levels are heuristics from published ranges for conversational speech and earnings-call text,
not a fitted model; the Study tab is where you find out whether the score predicts anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# signal: (calm level, stressed level, weight)
REF = {
    "pitch_cv": (0.12, 0.30, 0.15),
    "jitter": (0.025, 0.07, 0.10),     # frame-to-frame pitch change (YIN), not cycle-level jitter
    "pause_ratio": (0.15, 0.40, 0.10),
    "rate_shift": (0.0, 0.25, 0.10),   # |words/sec vs the speaker's own median| / median
    "negative": (0.05, 0.45, 0.20),
    "hedges_per_100w": (1.0, 5.0, 0.20),
    "fillers_per_100w": (0.0, 2.5, 0.15),
}
VOICE = {"pitch_cv", "jitter", "pause_ratio", "rate_shift"}


def _scale(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def segments(df: pd.DataFrame) -> pd.DataFrame:
    """Adds rate_shift and a per-segment stress score (0-100)."""
    d = df.copy()
    if "words_per_sec" in d and d["words_per_sec"].notna().any():
        med = d["words_per_sec"].median()
        d["rate_shift"] = (d["words_per_sec"] - med).abs() / med
    parts, wsum = 0, 0
    for k, (lo, hi, w) in REF.items():
        if k in d and d[k].notna().any():
            parts = parts + w * _scale(d[k].fillna(d[k].median()), lo, hi)
            wsum += w
    d["stress"] = 100 * parts / wsum if wsum else np.nan
    return d


def call_summary(d: pd.DataFrame, qa: int | None) -> dict:
    w = d["words"].clip(lower=1)
    wavg = lambda s: float(np.average(s.fillna(s.median()), weights=w)) if s.notna().any() else np.nan  # noqa: E731
    comp = {k: wavg(d[k]) for k in REF if k in d}
    out = {"stress": wavg(d["stress"]), **comp, "has_voice": any(k in d and d[k].notna().any() for k in VOICE)}
    if qa is not None and 0 < qa < len(d):
        pre, post = d.iloc[:qa], d.iloc[qa:]
        out["stress_prepared"] = float(np.average(pre["stress"], weights=pre["words"].clip(lower=1)))
        out["stress_qa"] = float(np.average(post["stress"], weights=post["words"].clip(lower=1)))
    return out

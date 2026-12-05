"""Audio → transcript (Whisper) → per-segment voice features (librosa).

Voice stress research points at a handful of measurable changes: higher and more variable pitch, pitch jitter,
faster or more halting speech, more pauses. None is a lie detector; together they're a nervousness proxy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

SR = 16000


def load(path: str, max_minutes: float | None = None) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True, duration=max_minutes * 60 if max_minutes else None)
    return y


@lru_cache(maxsize=2)
def _whisper(size: str):
    import whisper

    return whisper.load_model(size)


def transcribe(y: np.ndarray, size: str = "base") -> list[dict]:
    m = _whisper(size)
    out = m.transcribe(y.astype(np.float32), language="en", fp16=False, verbose=None, condition_on_previous_text=False)
    return [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()} for s in out["segments"] if s["text"].strip()]


def acoustic(y: np.ndarray, segments: list[dict]) -> pd.DataFrame:
    import librosa

    rows = []
    for s in segments:
        a, b = int(s["start"] * SR), int(s["end"] * SR)
        x = y[a:b]
        if len(x) < SR * 0.4:
            rows.append({})
            continue
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
        thr = max(0.01, np.percentile(rms, 30) * 0.6)
        voiced = rms > thr
        f0 = librosa.yin(x, fmin=65, fmax=400, sr=SR, frame_length=1024, hop_length=256)
        f0 = f0[: len(voiced)][voiced[: len(f0)]]
        f0 = f0[(f0 > 70) & (f0 < 390)]
        words = len(s["text"].split())
        dur_voiced = voiced.sum() * 256 / SR
        rows.append({
            "pitch_hz": float(np.median(f0)) if len(f0) > 5 else np.nan,
            "pitch_cv": float(np.std(f0) / np.mean(f0)) if len(f0) > 5 else np.nan,
            "jitter": float(np.mean(np.abs(np.diff(f0))) / np.mean(f0)) if len(f0) > 6 else np.nan,
            "energy_cv": float(np.std(rms[voiced]) / (np.mean(rms[voiced]) + 1e-9)) if voiced.any() else np.nan,
            "pause_ratio": float(1 - voiced.mean()),
            "words_per_sec": words / max(dur_voiced, 0.3),
        })
    return pd.DataFrame(rows)

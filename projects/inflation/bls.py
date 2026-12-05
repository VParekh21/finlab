"""US Bureau of Labor Statistics CPI series (public API v1, or v2 with BLS_API_KEY)."""
from __future__ import annotations

import pandas as pd
import requests

from core.cache import DAY, cached_json
from core.config import env


class BlsError(RuntimeError):
    pass


def fetch(series: list[str], start_year: int, end_year: int) -> pd.DataFrame:
    """Monthly index values, one column per series, indexed by month start."""
    key = env("BLS_API_KEY")
    url = "https://api.bls.gov/publicAPI/v2/timeseries/data/" if key else "https://api.bls.gov/publicAPI/v1/timeseries/data/"

    def load():
        body = {"seriesid": series, "startyear": str(start_year), "endyear": str(end_year)}
        if key:
            body["registrationkey"] = key
        r = requests.post(url, json=body, timeout=40)
        r.raise_for_status()
        j = r.json()
        if j.get("status") != "REQUEST_SUCCEEDED":
            raise BlsError("; ".join(j.get("message", [])) or "BLS request failed")
        return j["Results"]["series"]

    data = cached_json("bls", f"{','.join(sorted(series))}-{start_year}-{end_year}-{bool(key)}", 1 * DAY, load)
    cols = {}
    for s in data:
        pts = {}
        for d in s["data"]:
            if not d["period"].startswith("M") or d["period"] == "M13":
                continue
            try:
                pts[pd.Timestamp(int(d["year"]), int(d["period"][1:]), 1)] = float(d["value"])
            except ValueError:
                continue
        cols[s["seriesID"]] = pd.Series(pts)
    return pd.DataFrame(cols).sort_index()

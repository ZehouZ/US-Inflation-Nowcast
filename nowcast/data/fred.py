"""FRED / ALFRED client. Needs FRED_API_KEY."""
from __future__ import annotations

import os

import pandas as pd
import requests

URL = "https://api.stlouisfed.org/fred/series/observations"


def fetch(series_id: str, start: str = "2000-01-01", realtime: str | None = None) -> pd.Series:
    """Return a FRED series. `realtime` (YYYY-MM-DD) pulls the ALFRED vintage
    as it stood on that date, for honest real-time backtests."""
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not set")
    params = {"series_id": series_id, "api_key": key, "file_type": "json",
              "observation_start": start}
    if realtime:
        params.update(realtime_start=realtime, realtime_end=realtime)
    r = requests.get(URL, params=params, timeout=30)
    r.raise_for_status()
    obs = r.json()["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs}, name=series_id)
    return pd.to_numeric(s, errors="coerce").dropna().sort_index()

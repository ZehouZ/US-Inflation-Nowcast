"""ALFRED real-time vintages, for honest backtests.

One call per series returns every vintage of every observation
(realtime_start/realtime_end per value). From that we rebuild the series as
it stood on any date, and the first-release value of each month."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.stlouisfed.org/fred/series/observations"


def fetch_vintages(series_id: str, start: str = "2000-01-01", cache_dir: str | Path = ".cache",
                   max_age_hours: float | None = None) -> pd.DataFrame:
    """max_age_hours=None: cache kept forever (backtests); live runs pass an age."""
    import time
    p = Path(cache_dir) / f"alfred_{series_id}.pkl"
    if p.exists() and (max_age_hours is None or time.time() - p.stat().st_mtime < max_age_hours * 3600):
        return pd.read_pickle(p)
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not set")
    r = requests.get(URL, params={"series_id": series_id, "api_key": key, "file_type": "json",
                                  "observation_start": start, "realtime_start": "1776-07-04",
                                  "realtime_end": "9999-12-31"}, timeout=180)
    if not r.ok:  # don't let the URL (with the key) reach logs
        raise RuntimeError(f"ALFRED HTTP {r.status_code} for {series_id}")
    df = pd.DataFrame(r.json()["observations"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df["rt_start"] = pd.to_datetime(df["realtime_start"])
    df["rt_end"] = pd.to_datetime(df["realtime_end"].replace("9999-12-31", "2262-04-01"))
    df = df.dropna(subset=["value"])[["date", "rt_start", "rt_end", "value"]]
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    df.to_pickle(tmp)
    os.replace(tmp, p)
    return df


def as_of(v: pd.DataFrame, date) -> pd.Series:
    """The series exactly as published on `date` (unreleased months absent)."""
    d = pd.Timestamp(date)
    x = v[(v.rt_start <= d) & (v.rt_end >= d)]
    return x.set_index("date")["value"].sort_index()


def first_release_dates(v: pd.DataFrame) -> pd.Series:
    """Date each observation was first published."""
    return v.groupby("date")["rt_start"].min()

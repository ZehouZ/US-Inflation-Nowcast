"""Cleveland Fed inflation nowcasts (Knotek-Zaman), from the JSON files behind
https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting.

nowcast_month.json holds one FusionCharts object per target month (2013-07
on), each with the full daily path of m/m nowcasts for CPI, core CPI, PCE and
core PCE. That gives both today's numbers and a real-time history to use as a
benchmark in backtests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_{kind}.json"
SERIES = {"CPI Inflation": "cpi", "Core CPI Inflation": "cpi_core",
          "PCE Inflation": "pce", "Core PCE Inflation": "pce_core"}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}


def fetch_raw(kind: str = "month", timeout: int = 60) -> list:
    r = requests.get(URL.format(kind=kind), headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.json()


def parse(raw: list) -> pd.DataFrame:
    """Long table: target (month start), measure, date (nowcast date), value (m/m %)."""
    rows = []
    for entry in raw:
        target = pd.Timestamp(entry["chart"]["subcaption"] + "-01")
        for ds in entry.get("dataset", []):
            measure = SERIES.get(ds.get("seriesname"))
            if measure is None:  # the "Actual ..." series
                continue
            for pt in ds.get("data", []):
                v = pt.get("value", "")
                if v in ("", None):
                    continue
                md = pt["tooltext"].split("{br}")[1]  # MM/DD, no year
                mo, dy = (int(x) for x in md.split("/"))
                # windows run past year end: a month before the target's is next year
                yr = target.year + (1 if mo < target.month else 0)
                rows.append((target, measure, pd.Timestamp(yr, mo, dy), float(v)))
    return pd.DataFrame(rows, columns=["target", "measure", "date", "value"])


def load(cache_dir: str | Path = ".cache", max_age_hours: float = 6) -> pd.DataFrame:
    """Parsed month nowcasts, cached as a pickle (the JSON is ~8 MB)."""
    import time
    p = Path(cache_dir) / "clevelandfed_month.pkl"
    if p.exists() and time.time() - p.stat().st_mtime < max_age_hours * 3600:
        return pd.read_pickle(p)
    df = parse(fetch_raw("month"))
    p.parent.mkdir(exist_ok=True)
    df.to_pickle(p)
    return df


def asof(df: pd.DataFrame, date) -> pd.DataFrame:
    """Latest Cleveland nowcast per (target, measure) published on or before `date`."""
    d = df[df.date <= pd.Timestamp(date)].sort_values("date")
    return d.groupby(["target", "measure"]).tail(1).set_index(["target", "measure"])

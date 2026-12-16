"""BLS Public Data API v2, for CPI detail that FRED does not carry
(e.g. CUSR0000SETE, motor vehicle insurance SA).

No key needed (10 years per request, 25 requests a day); set BLS_API_KEY for
the registered limits (20 years, 500 a day). BLS keeps no vintages, so real-
time backtests see the latest seasonal factors for these series."""
from __future__ import annotations

import os

import pandas as pd
import requests

URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"


def parse(payload: dict) -> pd.Series:
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS: {payload.get('status')} {payload.get('message')}")
    out = {}
    for ser in payload["Results"]["series"]:
        for o in ser["data"]:
            p = o["period"]
            if not p.startswith("M") or p == "M13":  # skip annual averages
                continue
            try:
                out[pd.Timestamp(int(o["year"]), int(p[1:]), 1)] = float(o["value"])
            except ValueError:  # "-" for missing months (e.g. Oct 2025)
                continue
    return pd.Series(out, dtype=float).sort_index()


def fetch(series_id: str, start: str = "2005-01-01") -> pd.Series:
    key = os.environ.get("BLS_API_KEY")
    span = 20 if key else 10
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp.today().year
    parts = []
    for a in range(y0, y1 + 1, span):
        body = {"seriesid": [series_id], "startyear": str(a), "endyear": str(min(a + span - 1, y1))}
        if key:
            body["registrationkey"] = key
        r = requests.post(URL, json=body, timeout=60)
        if not r.ok:
            raise RuntimeError(f"BLS HTTP {r.status_code} for {series_id}")
        parts.append(parse(r.json()))
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = series_id
    return s[s.index >= pd.Timestamp(start)]

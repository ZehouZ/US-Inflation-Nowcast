"""EIA API v2 weekly retail gasoline. Needs EIA_API_KEY (free).

EIA posts the Monday survey on Monday evening, usually a few hours before it
reaches FRED's GASREGW, which is why it sits first in the default config."""
from __future__ import annotations

import os

import pandas as pd
import requests

URL = "https://api.eia.gov/v2/petroleum/pri/gnd/data/"


def fetch(series_id: str, start: str = "2000-01-01") -> pd.Series:
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise RuntimeError("EIA_API_KEY not set")
    params = {"api_key": key, "frequency": "weekly", "data[0]": "value",
              "facets[series][]": series_id, "start": start,
              "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000}
    r = requests.get(URL, params=params, timeout=30)
    if not r.ok:  # keep the key out of logs
        raise RuntimeError(f"EIA HTTP {r.status_code} for {series_id}")
    rows = r.json()["response"]["data"]
    s = pd.Series({pd.Timestamp(x["period"]): x["value"] for x in rows}, name=series_id)
    return pd.to_numeric(s, errors="coerce").dropna().sort_index()

"""Manheim Used Vehicle Value Index (Cox Automotive), free monthly Excel file.

The file is linked from Cox's monthly article
  https://www.coxautoinc.com/insights/manheim-used-vehicle-value-index-<month>-<year>-trends/
so we look for the latest article over the past few months and take the .xlsx
link from it. Sheet DATA: monthly since 1997, 'Index (1/97 = 100)', SA.
Each file is the current vintage (seasonal factors are re-estimated), so
history can shift slightly from month to month."""
from __future__ import annotations

import io
import re

import pandas as pd
import requests

ARTICLE = "https://www.coxautoinc.com/insights/manheim-used-vehicle-value-index-{month}-{year}-trends/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
XLSX = re.compile(r'https?://[^"\']+Manheim-Used-Vehicle-Value-Index[^"\']*\.xlsx', re.I)


def latest_xlsx_url(today: pd.Timestamp | None = None, months_back: int = 4) -> str:
    t = (today or pd.Timestamp.today()).to_period("M")
    for k in range(1, months_back + 1):
        p = t - k
        url = ARTICLE.format(month=p.strftime("%B").lower(), year=p.year)
        r = requests.get(url, headers=UA, timeout=30)
        if r.ok:
            m = XLSX.search(r.text)
            if m:
                return m.group(0)
    raise RuntimeError("no Manheim xlsx link found in recent Cox articles")


def parse(content: bytes) -> pd.Series:
    df = pd.read_excel(io.BytesIO(content), sheet_name="DATA")
    date_col = df.columns[0]
    idx_col = next(c for c in df.columns if str(c).lower().startswith("index ("))
    s = pd.Series(pd.to_numeric(df[idx_col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[date_col], errors="coerce"), name="manheim").dropna()
    s = s[s.index.notna()]
    s.index = s.index.to_period("M").to_timestamp()
    return s.sort_index()


def fetch(series: str = "index", start: str = "1997-01-01") -> pd.Series:
    r = requests.get(latest_xlsx_url(), headers=UA, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Manheim xlsx HTTP {r.status_code}")
    s = parse(r.content)
    return s[s.index >= pd.Timestamp(start)]

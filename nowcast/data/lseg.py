"""LSEG Data Library wrapper (pip install lseg-data).

Runs against your local Workspace desktop session or a Data Platform session
defined in lseg-data.config.json. The session is opened once and reused.

Futures continuations (RBc1, LCOc1, ...) and FX (CNY=) come back as daily
prices; economic-indicator RICs come back with one row per period. If the
requested field is missing, the first available price-like field is used, so
the same call works for both."""
from __future__ import annotations

import pandas as pd

_session_open = False
PREFERRED = ["TRDPRC_1", "SETTLE", "CLOSE", "MID_PRICE", "VALUE", "BID", "HST_CLOSE", "ASK"]


def _ld():
    import lseg.data as ld  # optional dependency
    global _session_open
    if not _session_open:
        ld.open_session()
        _session_open = True
    return ld


def _pick(df: pd.DataFrame, field: str | None) -> pd.Series:
    cols = list(df.columns)
    for c in ([field] if field else []) + PREFERRED:
        if c in cols:
            return pd.to_numeric(df[c], errors="coerce")
    num = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    if num.empty:
        raise RuntimeError("no numeric column")
    return num.iloc[:, 0]


def _window(ld, ric, field, interval, start, end):
    try:
        df = ld.get_history(universe=ric, fields=[field] if field else None, interval=interval,
                            start=start, end=end)
    except Exception:
        df = None
    if df is None or df.empty:  # field not offered for this RIC: take what it has
        try:
            df = ld.get_history(universe=ric, interval=interval, start=start, end=end)
        except Exception:
            df = None
    return None if df is None or df.empty else _pick(df, field).dropna()


def fetch(ric: str, field: str | None = "TRDPRC_1", start: str = "2000-01-01",
          interval: str = "daily", years_per_call: int = 5) -> pd.Series:
    """Full history. get_history needs an explicit end date (without one it
    returns only the last ~20 rows), and long single requests time out, so
    history is pulled in windows of a few years."""
    ld = _ld()
    t0, end = pd.Timestamp(start), pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    parts = []
    while t0 < end:
        t1 = min(t0 + pd.DateOffset(years=years_per_call), end)
        x = _window(ld, ric, field, interval, f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}")
        if x is not None:
            parts.append(x)
        t0 = t1
    if not parts:
        raise RuntimeError(f"LSEG returned nothing for {ric}")
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")]
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    s.name = ric
    return s.sort_index()


def search(query: str, top: int = 5) -> pd.DataFrame:
    """Free-text instrument search (used by scripts/check_lseg.py to find RICs
    for series whose codes could not be verified)."""
    ld = _ld()
    return ld.discovery.search(query=query, top=top)


def close() -> None:
    global _session_open
    if _session_open:
        import lseg.data as ld
        ld.close_session()
        _session_open = False

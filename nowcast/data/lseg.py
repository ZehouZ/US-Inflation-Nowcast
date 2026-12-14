"""LSEG Data Library wrapper (pip install lseg-data).

Runs against your local Workspace desktop session or a Data Platform session
defined in lseg-data.config.json. The session is opened once and reused."""
from __future__ import annotations

import pandas as pd

_session_open = False


def _ld():
    import lseg.data as ld  # optional dependency
    global _session_open
    if not _session_open:
        ld.open_session()
        _session_open = True
    return ld


def fetch(ric: str, field: str = "TRDPRC_1", start: str = "2000-01-01") -> pd.Series:
    ld = _ld()
    df = ld.get_history(universe=ric, fields=[field], interval="daily", start=start)
    if df is None or df.empty:
        raise RuntimeError(f"LSEG returned nothing for {ric}")
    col = field if field in df.columns else df.select_dtypes("number").columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    s.name = ric
    return s.sort_index()


def close() -> None:
    global _session_open
    if _session_open:
        import lseg.data as ld
        ld.close_session()
        _session_open = False

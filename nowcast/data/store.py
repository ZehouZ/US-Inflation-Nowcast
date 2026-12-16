"""Canonical data store: one pandas Series per named input, from any source."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import bls, eia, fred, lseg, manheim

log = logging.getLogger(__name__)
FETCHERS = {"fred": fred.fetch, "eia": eia.fetch, "lseg": lseg.fetch, "manheim": manheim.fetch, "bls": bls.fetch}


@dataclass
class DataStore:
    """Holds monthly (month-start index), weekly and daily series."""

    series: dict[str, pd.Series] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)

    def __getitem__(self, k: str) -> pd.Series:
        return self.series[k]

    def __contains__(self, k: str) -> bool:
        return k in self.series and len(self.series[k]) > 0

    def asof(self, date, release_lag_days: dict | None = None) -> "DataStore":
        """Slice to what was knowable on `date`. Monthly series are masked by
        approximate release lags; daily/weekly series by observation date.
        (Uses latest-vintage values: revisions are not undone.)"""
        date = pd.Timestamp(date)
        lags = release_lag_days or {}
        out = {}
        for k, s in self.series.items():
            if _is_monthly(s):
                lag = lags.get(k, lags.get("pce" if k.startswith("pce") else "cpi", 12))
                avail = s.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag)
                out[k] = s[avail <= date]
            else:
                out[k] = s[s.index <= date]
        return DataStore(out, dict(self.sources))


def _is_monthly(s: pd.Series) -> bool:
    if len(s) < 3:
        return True
    return bool(np.median(np.diff(s.index.values).astype("timedelta64[D]").astype(int)) > 25)


def _to_month_start(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.index = s.index.to_period("M").to_timestamp()
    return s.groupby(level=0).last()


def _fetch_one(spec: dict, start: str) -> tuple[pd.Series, str]:
    for src in spec.get("sources") or []:
        name = next(k for k in src if k in FETCHERS)
        try:
            kw = {k: src[k] for k in ("field", "interval") if name == "lseg" and k in src}
            s = FETCHERS[name](src[name], start=start, **kw)
            if len(s):
                return s, f"{name}:{src[name]}"
        except Exception as e:  # fall through to next source
            log.info("source %s:%s failed: %s", name, src[name], e)
    raise RuntimeError(f"all sources failed: {spec['sources']}")


def load_all(cfg: dict, use_cache: bool = True) -> DataStore:
    cache = Path(cfg.get("cache_dir", ".cache"))
    cache.mkdir(exist_ok=True)
    max_age = cfg.get("cache_max_age_hours", 6) * 3600
    store = DataStore()
    for name, spec in cfg["series"].items():
        p = cache / f"{name}.pkl"
        if use_cache and p.exists() and time.time() - p.stat().st_mtime < max_age:
            s, src = pd.read_pickle(p)
        else:
            try:
                s, src = _fetch_one(spec, cfg.get("history_start", "2005-01-01"))
            except RuntimeError as e:
                log.warning("%s: %s", name, e)
                continue
            # atomic write: parallel runs (backtests) must never read a half-written file
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            pd.to_pickle((s, src), tmp)
            os.replace(tmp, p)
        store.series[name] = postprocess(s, spec)
        store.sources[name] = src
    lseg.close()
    return store


def postprocess(s: pd.Series, spec: dict) -> pd.Series:
    if spec["freq"] == "M":
        s = _to_month_start(s)
        if spec.get("units") == "annualized_pct":
            # Cleveland Fed median CPI is an annualized m/m % change: turn
            # it into an index so every monthly series is handled alike.
            s = 100 * np.exp(np.log1p(s / 100).div(12).cumsum())
    return s.astype(float)


def first_release_wanted(name: str, cfg: dict) -> bool:
    """fit_first_release: list of series-name prefixes (true = all)."""
    f = cfg.get("fit_first_release")
    if f is True:
        return True
    return bool(f) and any(name.startswith(p) for p in f)


def attach_first_release(store: DataStore, cfg: dict, max_age_hours: float = 20) -> DataStore:
    """Live runs: first prints from ALFRED for the series in fit_first_release
    (re-downloaded when the cache is older than max_age_hours)."""
    from . import alfred
    if not cfg.get("fit_first_release"):
        return store
    first = {}
    for name, src in store.sources.items():
        spec = cfg["series"].get(name, {})
        if spec.get("freq") != "M" or not str(src).startswith("fred:") or not first_release_wanted(name, cfg):
            continue
        try:
            v = alfred.fetch_vintages(src.split(":", 1)[1], cfg.get("history_start", "2005-01-01"),
                                      cfg.get("cache_dir", ".cache"), max_age_hours=max_age_hours)
        except Exception as e:
            log.warning("%s: no ALFRED vintages (%s); fitting on latest data", name, e)
            continue
        out = {}
        for m, d in alfred.first_release_dates(v).items():
            s = postprocess(alfred.as_of(v, d), spec)
            prev = m - pd.DateOffset(months=1)
            if m in s.index and prev in s.index and s[m] > 0 and s[prev] > 0:
                out[m] = np.log(s[m] / s[prev])
        first[name] = pd.Series(out, dtype=float).sort_index()
    store.first = first
    return store


class Vintages:
    """Real-time view for backtests: monthly series that came from FRED are
    rebuilt from ALFRED as published on the nowcast date; everything else
    (daily market prices, which are not revised; series without vintages) is
    masked by release lags as before."""

    def __init__(self, store: DataStore, cfg: dict):
        from . import alfred
        self.cfg, self.v, self._first = cfg, {}, {}
        for name, src in store.sources.items():
            spec = cfg["series"].get(name, {})
            if spec.get("freq") != "M" or not str(src).startswith("fred:"):
                continue
            try:
                self.v[name] = alfred.fetch_vintages(src.split(":", 1)[1], cfg.get("history_start", "2005-01-01"),
                                                     cfg.get("cache_dir", ".cache"))
            except Exception as e:
                log.warning("%s: no ALFRED vintages (%s); using latest data with release lags", name, e)

    def asof(self, store: DataStore, date, lags: dict) -> DataStore:
        from . import alfred
        out = store.asof(date, lags)
        for name, v in self.v.items():
            s = alfred.as_of(v, date)
            if len(s):
                out.series[name] = postprocess(s, self.cfg["series"][name])
        if self.cfg.get("fit_first_release"):
            # first prints, for fitting equations on what the nowcast is scored
            # against (engine masks them to months already published)
            out.first = {k: self.first_release_mm(k) for k in self.v if first_release_wanted(k, self.cfg)}
        return out

    def release_date(self, name: str, month) -> pd.Timestamp | None:
        """Date month `month` of series `name` was first published."""
        from . import alfred
        v = self.v.get(name)
        if v is None:
            return None
        d = alfred.first_release_dates(v)
        return d.get(pd.Timestamp(month))

    def first_release_mm(self, name: str) -> pd.Series:
        """m/m log change of each month as first published (both months taken
        from the vintage in which month m first appeared)."""
        from . import alfred
        if name in self._first:
            return self._first[name]
        v = self.v.get(name)
        if v is None:
            return pd.Series(dtype=float)
        out = {}
        for m, d in alfred.first_release_dates(v).items():
            s = postprocess(alfred.as_of(v, d), self.cfg["series"][name])
            prev = m - pd.DateOffset(months=1)
            if m in s.index and prev in s.index and s[m] > 0 and s[prev] > 0:
                out[m] = np.log(s[m] / s[prev])
        self._first[name] = pd.Series(out, dtype=float).sort_index()
        return self._first[name]

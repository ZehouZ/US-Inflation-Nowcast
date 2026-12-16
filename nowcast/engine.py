"""Nowcast engine: fits every block on data known at the as-of date, then
walks forward month by month through unpublished months, propagating Monte
Carlo draws through the block structure:

    RBOB (daily) ─┐
    pump (weekly) ┴─> gasoline CPI ─┐
    Henry Hub (daily) -> energy services CPI ─┴─> energy CPI ─┐
    food CPI (AR) ────────────────────────────────────────────┼─> headline CPI
    shelter, median CPI, own lags ─> core CPI ────────────────┘
    core CPI + S&P 500 (portfolio-management fees) ─> core PCE
    core PCE + food CPI + energy CPI ─> headline PCE
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.store import DataStore
from .models.bridge import _is_month, Bridge, Paths
from .models.gasoline import GasolineModel

log = logging.getLogger(__name__)

HEADLINE = {"cpi": "CPI", "cpi_core": "Core CPI", "pce": "PCE", "pce_core": "Core PCE"}
DIAGNOSTIC = {"cpi_energy": "CPI energy", "cpi_gas_sa": "CPI gasoline", "cpi_food": "CPI food",
              "cpi_energy_services": "CPI energy services", "cpi_shelter": "CPI shelter"}


def log_mm(s: pd.Series) -> pd.Series:
    return np.log(s).diff().dropna()


def break_months(cfg: dict | None, name: str) -> set[pd.Timestamp]:
    out = set()
    for b in (cfg or {}).get("data_breaks") or []:
        if name in b.get("series", []):
            out |= {pd.Timestamp(m) for m in b["months"]}
    return out


def indicator_series(s: pd.Series, name: str, cfg: dict) -> pd.Series:
    """Monthly indicator in model units (see dfm.indicators in the config):
    daily series become complete-month averages; then logdiff (100 x log m/m),
    level or diff; NSA series lose their month-of-year means."""
    ic = (cfg.get("dfm", {}).get("indicators") or {}).get(name, {})
    src = ic.get("series", name)  # several indicators can share a series (e.g. lags)
    spec = cfg["series"].get(src, {})
    tr = ic.get("transform", "logdiff")
    s = s.dropna()
    if spec.get("freq") in ("D", "W"):
        last = s.index.max()
        s = s.groupby(s.index.to_period("M")).mean()
        s.index = s.index.to_timestamp()
        if len(s) and last < s.index[-1] + pd.offsets.MonthEnd(0) - pd.Timedelta(days=3):
            s = s.iloc[:-1]  # month not complete yet
    if tr in ("logdiff", "logdiff_ma3"):
        x = 100 * monthly_log_change(s, src, cfg)
        if tr == "logdiff_ma3":  # smoother for noisy series such as rents
            x = x.reindex(pd.date_range(x.index.min(), x.index.max(), freq="MS")).rolling(3).mean().dropna()
    else:
        full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
        x = (full.diff() if tr == "diff" else full)
        bad = [m for m in break_months(cfg, src) if m in x.index]
        x[bad] = np.nan
        x = x.dropna()
    if spec.get("nsa") and len(x) > 36:
        x = x - x.groupby(x.index.month).transform("mean") + x.mean()
    if ic.get("lag"):  # value for month m-lag is used as information about month m
        x.index = x.index + pd.DateOffset(months=int(ic["lag"]))
    return x


def monthly_log_change(s: pd.Series, name: str = "", cfg: dict | None = None) -> pd.Series:
    """One-month log change of a monthly index. A month missing from the
    source (e.g. October 2025 CPI, never published) leaves NaN for itself and
    the month after, instead of a multi-month change labelled as one month.
    Months listed under `data_breaks` for this series are dropped too."""
    s = s.dropna()
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
    d = np.log(full).diff()
    bad = [m for m in break_months(cfg, name) if m in d.index]
    d[bad] = np.nan
    return d.dropna()


def monthly_avg_hold(daily: pd.Series, through: pd.Timestamp) -> pd.Series:
    """Monthly average of a daily price, holding the last print flat to the end
    of `through`'s month (martingale assumption for the unobserved days)."""
    end = through + pd.offsets.MonthEnd(0)
    cal = daily.dropna().resample("D").last().reindex(
        pd.date_range(daily.index.min(), end, freq="D")).ffill()
    m = cal.groupby(cal.index.to_period("M")).mean()
    m.index = m.index.to_timestamp()
    return m


def block_specs(cfg: dict, have: set[str]) -> list[Bridge]:
    """Bridge equations in evaluation order. Optional regressors are dropped
    when their series is missing."""
    mc = cfg["models"]

    def B(target, feats, key):
        feats = [f for f in feats if f[0] in have or f[0] == "jan"]
        c = mc.get(key, {})
        return Bridge(target, feats, c.get("window_months", 180), c.get("ridge", 0.0), c.get("exclude", []))

    return [
        B("cpi_energy_services", [("cpi_energy_services", 1), ("hh", 1), ("hh", 2)], "energy_services"),
        B("cpi_energy", [("cpi_gas_sa", 0), ("cpi_energy_services", 0)], "energy"),
        B("cpi_food", [("cpi_food", 1), ("cpi_food", 2)], "food"),
        B("cpi_shelter", [("cpi_shelter", 1), ("cpi_shelter", 2)], "food"),
        B("cpi_core", [("cpi_core", 1), ("cpi_core", 2), ("cpi_core", 3), ("cpi_median", 1),
                       ("cpi_shelter", 0), ("jan", 0)], "core_cpi"),
        B("cpi_median", [("cpi_core", 0)], "core_cpi"),
        B("cpi", [("cpi_core", 0), ("cpi_food", 0), ("cpi_energy", 0)], "headline_cpi"),
        B("pce_core", [("cpi_core", 0), *([("spx", 0), ("spx", 1)] if cfg.get("spx_in_core_pce") else []),
                       ("jan", 0)], "core_pce"),
        B("pce", [("pce_core", 0), ("cpi_food", 0), ("cpi_energy", 0)], "headline_pce"),
    ]


class WeightedIdentity:
    """Aggregate as a relative-importance identity:
        P_t/P_{t-1} - 1 = sum_i w_{i,t-1} (P_i,t/P_i,t-1 - 1) + e_t,
    with w_{i,t-1} = w_i,base * (P_i,t-1/P_i,base) / (P_t-1/P_base), i.e. BLS
    weights rolled forward (and backward) by relative price changes. e_t
    (rounding, chaining, items outside the listed components) is bootstrapped
    from recent history."""

    def __init__(self, target: str, weights: dict[str, float], base: str, window: int = 72):
        self.target, self.weights, self.base, self.window = target, weights, pd.Timestamp(base), window

    def _w(self, levels: dict[str, pd.Series], month: pd.Timestamp) -> dict[str, float]:
        prev = month - pd.DateOffset(months=1)

        def lvl(k, m):
            s = levels[k].dropna()
            return float(s[s.index <= m].iloc[-1])  # last known level if m not yet published
        tot = sum(self.weights.values())
        rel_all = lvl(self.target, prev) / lvl(self.target, self.base)
        w = {k: v / tot * (lvl(k, prev) / lvl(k, self.base)) / rel_all for k, v in self.weights.items()}
        z = sum(w.values())  # renormalize: components listed may not span the whole index exactly
        return {k: v / z for k, v in w.items()}

    def fit(self, hist: dict[str, pd.Series], levels: dict[str, pd.Series]) -> "WeightedIdentity":
        y = hist[self.target].dropna()
        rows = []
        for m in y.index[-self.window * 2:]:
            if all(m in hist[k].index for k in self.weights):
                w = self._w(levels, m)
                x = sum(w[k] * np.expm1(hist[k][m]) for k in self.weights)
                rows.append(np.expm1(y[m]) - x)
        self.resid = np.array(rows[-self.window:])
        self.levels = levels
        return self

    def draw(self, paths: Paths, month: pd.Timestamp, rng, n: int) -> np.ndarray:
        w = self._w(self.levels, month)
        x = sum(w[k] * np.expm1(paths.get(k, month)) for k in self.weights)
        return np.log1p(x + rng.choice(self.resid, size=n))

    def summary(self) -> dict:
        return {"target": self.target, "identity_weights_pct": {k: round(v, 3) for k, v in self.weights.items()},
                "resid_mean_bp": round(1e4 * float(self.resid.mean()), 2),
                "resid_sd_bp": round(1e4 * float(self.resid.std()), 2), "nobs": len(self.resid)}


class CoreBottomUp:
    """Core CPI built from components: listed components get their own bridge
    equations (with targeted predictors: Manheim for used cars, jet fuel for
    airfares, own lags for shelter), and everything else in core is one
    'rest' series defined by the same identity,
        core_t = sum_i s_i,t c_i,t + s_rest,t rest_t,
    with shares s_i,t = BLS relative importance rolled forward by relative
    price levels to t-1. Because 'rest' is defined with the same shares used
    to aggregate, approximate weights shift what 'rest' means but not the
    accounting."""

    target = "cpi_core"

    def __init__(self, weights: dict[str, float], core_weight: float, base: str):
        self.weights, self.core_weight, self.base = weights, core_weight, pd.Timestamp(base)

    def shares(self, levels: dict[str, pd.Series], month: pd.Timestamp) -> dict[str, float]:
        prev = month - pd.DateOffset(months=1)

        def lvl(k, m):
            x = levels[k].dropna()
            return float(x[x.index <= m].iloc[-1])
        rel_core = lvl("cpi_core", prev) / lvl("cpi_core", self.base)
        return {k: w / self.core_weight * (lvl(k, prev) / lvl(k, self.base)) / rel_core
                for k, w in self.weights.items()}

    def rest_history(self, hist: dict[str, pd.Series], levels: dict[str, pd.Series]) -> pd.Series:
        core = hist["cpi_core"].dropna()
        out = {}
        for m in core.index:
            if levels["cpi_core"].dropna().index.min() >= m or not all(m in hist[k].index for k in self.weights):
                continue
            sh = self.shares(levels, m)
            s_rest = 1 - sum(sh.values())
            x = np.expm1(core[m]) - sum(sh[k] * np.expm1(hist[k][m]) for k in self.weights)
            out[m] = np.log1p(x / s_rest)
        return pd.Series(out).sort_index()

    def fit(self, hist, levels):
        self.levels = levels
        return self

    def draw(self, paths: Paths, month: pd.Timestamp, rng, n: int) -> np.ndarray:
        sh = self.shares(self.levels, month)
        s_rest = 1 - sum(sh.values())
        x = sum(sh[k] * np.expm1(paths.get(k, month)) for k in self.weights)
        x = x + s_rest * np.expm1(paths.get("core_rest", month))
        return np.log1p(np.broadcast_to(x, (n,)).copy())

    def summary(self) -> dict:
        last = self.levels["cpi_core"].dropna().index.max() + pd.DateOffset(months=1)
        return {"target": self.target, "bottom_up_shares_of_core":
                {k: round(v, 4) for k, v in self.shares(self.levels, last).items()}}


class FallbackBridge:
    """Use `primary` when all its same-month inputs are published (e.g. PCE
    the day before its release, with CPI and PPI out), else `fallback`."""

    def __init__(self, primary: Bridge, fallback: Bridge):
        self.primary, self.fallback, self.target = primary, fallback, primary.target

    def fit(self, hist):
        self.primary.fit(hist)
        self.fallback.fit(hist)
        return self

    def draw(self, paths: Paths, month: pd.Timestamp, rng, n: int) -> np.ndarray:
        ok = all(paths.known(v, month - pd.DateOffset(months=lag))
                 for v, lag in self.primary.features if v != "jan" and not v.startswith("cpi"))
        return (self.primary if ok else self.fallback).draw(paths, month, rng, n)

    def summary(self) -> dict:
        return {"primary": self.primary.summary(), "fallback": self.fallback.summary()}


PCE_TRANSLATION = [("cpi_core", 0), ("cpi_shelter", 0), ("cpi_medical_services", 0), ("cpi_airfares", 0),
                   ("ppi_airline", 0), ("ppi_physicians", 0), ("ppi_hospitals", 0),
                   ("ppi_health_insurance", 0), ("jan", 0)]


def core_bottom_up_specs(cfg: dict, have: set[str]) -> list[Bridge]:
    """Component bridges for the bottom-up core CPI, in evaluation order."""
    c = cfg["models"].get("core_cpi", {})
    w, ex = c.get("window_months", 180), c.get("exclude", [])

    def B(target, feats):
        return Bridge(target, [f for f in feats if f[0] in have or f[0] == "jan" or _is_month(f[0])], w, 0.5, ex)
    return [b for b in [
        B("cpi_shelter", [("cpi_shelter", 1), ("cpi_shelter", 2), ("cpi_shelter", 3)]),
        B("cpi_used_cars", [("cpi_used_cars", 1), ("cpi_used_cars", 2), ("manheim", 1), ("manheim", 2)]),
        B("cpi_new_vehicles", [("cpi_new_vehicles", 1), ("cpi_new_vehicles", 2)]),
        B("cpi_airfares", [("cpi_airfares", 1), ("jet", 0), ("jet", 1)]),
        B("cpi_apparel", [("cpi_apparel", 1), ("cpi_apparel", 2), ("jan", 0)]),
        B("cpi_medical_services", [("cpi_medical_services", 1), ("cpi_medical_services", 2)]),
        B("cpi_motor_insurance", [("cpi_motor_insurance", 1), ("cpi_motor_insurance", 2),
                                  ("cpi_motor_insurance", 3)]),
        B("cpi_vehicle_repair", [("cpi_vehicle_repair", 1), ("cpi_vehicle_repair", 2)]),
        B("cpi_lodging", [("cpi_lodging", 1), ("jan", 0)]),
        B("core_rest", [("core_rest", 1), ("core_rest", 2), ("core_rest", 3),
                        *([(f"m{k:02d}", 0) for k in range(1, 12)] if cfg.get("core_month_effects")
                          else [("jan", 0)])]),
    ] if b.target in have]


def identity_aggregators(cfg: dict) -> dict[str, WeightedIdentity]:
    ri = cfg.get("relative_importance")
    if not ri:
        return {}
    base = ri["base_month"]
    w = cfg["models"].get("headline_cpi", {}).get("window_months", 72)
    return {
        "cpi_energy": WeightedIdentity("cpi_energy", {"cpi_gas_sa": ri["cpi_energy"] - ri["cpi_energy_services"],
                                                      "cpi_energy_services": ri["cpi_energy_services"]}, base, w),
        "cpi": WeightedIdentity("cpi", {"cpi_core": ri["cpi_core"], "cpi_food": ri["cpi_food"],
                                        "cpi_energy": ri["cpi_energy"]}, base, w),
    }


@dataclass
class NowcastResult:
    asof: pd.Timestamp
    draws: dict[str, dict[pd.Timestamp, np.ndarray]]
    levels: dict[str, pd.Series]
    models: dict[str, dict]
    sources: dict[str, str]

    def table(self, which: dict | None = None) -> pd.DataFrame:
        rows = []
        for var, label in (which or HEADLINE).items():
            for m, l in sorted(self.draws.get(var, {}).items()):
                mm = 100 * np.expm1(l)
                yoy = self._yoy(var, m)
                q = np.percentile(mm, [5, 25, 50, 75, 95])
                rows.append({"measure": label, "month": m.strftime("%Y-%m"),
                             "mm": mm.mean(), "mm_sd": mm.std(), "mm_p05": q[0], "mm_p25": q[1],
                             "mm_p50": q[2], "mm_p75": q[3], "mm_p95": q[4],
                             "yoy": yoy.mean() if yoy is not None else np.nan,
                             "yoy_sd": yoy.std() if yoy is not None else np.nan})
        return pd.DataFrame(rows)

    def _yoy(self, var: str, month: pd.Timestamp):
        lev = self.levels.get(var)
        if lev is None:
            return None
        last = lev.index.max()
        base = month - pd.DateOffset(months=12)
        if base not in lev.index:
            return None
        cum = sum(self.draws[var][m] for m in sorted(self.draws[var]) if last < m <= month)
        return 100 * (np.exp(np.log(lev[last]) + cum - np.log(lev[base])) - 1)

    def print_probs(self, var: str, month: pd.Timestamp, min_p: float = 0.01) -> dict[str, float]:
        """Distribution of the published m/m, rounded to 0.1pp as BLS/BEA print it."""
        mm = np.round(100 * np.expm1(self.draws[var][month]), 1) + 0.0  # no "-0.0"
        vals, counts = np.unique(mm, return_counts=True)
        p = counts / counts.sum()
        return {f"{v:+.1f}": round(float(pi), 3) for v, pi in zip(vals, p) if pi >= min_p}


FIRST = "__first"  # suffix of first-release history used as the fitting target


def run(store: DataStore, cfg: dict, asof=None, horizon: int = 0) -> NowcastResult:
    asof = pd.Timestamp(asof or pd.Timestamp.today().normalize())
    sim = cfg.get("simulation", {})
    n, rng = int(sim.get("draws", 5000)), np.random.default_rng(sim.get("seed", 7))
    final = asof.to_period("M").to_timestamp() + pd.DateOffset(months=horizon)

    # ---- Monthly history in log m/m ----
    monthly = [k for k in ("cpi", "cpi_core", "cpi_food", "cpi_energy", "cpi_gas_sa", "cpi_gas_nsa",
                           "cpi_energy_services", "cpi_shelter", "cpi_median", "pce", "pce_core")
               if k in store]
    hist = {k: monthly_log_change(store[k], k, cfg) for k in monthly}
    for k, name in (("henry_hub", "hh"), ("spx", "spx")):
        if k in store:
            hist[name] = log_mm(monthly_avg_hold(store[k], final))
    levels = {k: store[k] for k in monthly}
    bu = cfg.get("core_bottom_up")
    core_bu = None
    if bu:
        comps = [k for k in bu["weights"] if k in store]
        if not comps:  # no component data (e.g. --demo): plain core equation
            bu = None
    if bu:
        for k in comps:
            hist[k] = monthly_log_change(store[k], k, cfg)
            levels[k] = store[k]
        if "jet_fuel" in store:
            hist["jet"] = log_mm(monthly_avg_hold(store["jet_fuel"], final))
        if "manheim" in store:
            hist["manheim"] = monthly_log_change(store["manheim"], "manheim", cfg)
        core_bu = CoreBottomUp({k: bu["weights"][k] for k in comps}, bu["core_weight"], bu["base_month"])
        hist["core_rest"] = core_bu.rest_history(hist, levels)
    if cfg.get("pce_translation"):
        for k in ("cpi_medical_services", "cpi_airfares", "cpi_shelter"):
            if k in store and k not in hist:
                hist[k] = monthly_log_change(store[k], k, cfg)
        for k in ("ppi_airline", "ppi_physicians", "ppi_hospitals", "ppi_health_insurance"):
            if k in store:
                hist[k] = indicator_series(store[k], k, cfg) / 100  # SA'd, log units
    first = getattr(store, "first", None) if cfg.get("fit_first_release") else None
    if first:  # equations fit on first prints; regressors stay as-of
        from .data.store import first_release_wanted
        for k in [k for k in hist if k in first and len(first[k]) and first_release_wanted(k, cfg)]:
            h = hist[k]
            f = first[k].reindex(h.index)
            hist[f"{k}{FIRST}"] = f.where(h.notna()).fillna(h)
        if core_bu is not None and f"cpi_core{FIRST}" in hist and first_release_wanted("core_rest", cfg):
            alt = {**hist, **{k: hist.get(f"{k}{FIRST}", hist[k]) for k in ["cpi_core", *core_bu.weights]}}
            hist[f"core_rest{FIRST}"] = core_bu.rest_history(alt, levels)
    have = set(hist)

    # ---- Fit ----
    gcfg = cfg["models"].get("gasoline", {})
    gas = GasolineModel(gcfg.get("ewma_halflife_days", 7), gcfg.get("seasonal_years", 5),
                        gcfg.get("window_months", 180), sim.get("gas_vol_window_days", 60))
    gas.fit(store["retail_gas"], store["rbob"] if "rbob" in store else None,
            hist["cpi_gas_nsa"], hist["cpi_gas_sa"])
    idents = identity_aggregators(cfg)
    specs = block_specs(cfg, have)
    if core_bu is not None:  # components first, then core as their identity
        specs = [b for b in specs if b.target not in ("cpi_core", "cpi_shelter")]
        i = next(i for i, b in enumerate(specs) if b.target == "cpi_median")
        specs = specs[:i] + core_bottom_up_specs(cfg, have) + [core_bu] + specs[i:]
    if cfg.get("pce_translation"):
        c = cfg["models"].get("core_pce", {})
        feats = [f for f in PCE_TRANSLATION if f[0] in have or f[0] == "jan"]
        specs = [FallbackBridge(Bridge("pce_core", feats, c.get("window_months", 120), 0.5, c.get("exclude", [])), b)
                 if b.target == "pce_core" else b for b in specs]
    bridges = [x.fit(hist, levels) if isinstance(x, CoreBottomUp)
               else idents[x.target].fit(hist, levels) if x.target in idents else x.fit(hist)
               for x in specs]
    models = {"gasoline": gas.summary(), **{b.target: b.summary() for b in bridges}}

    # ---- Walk forward ----
    paths = Paths(hist)
    first = min(hist[k].index.max() for k in ("cpi", "pce", "cpi_core", "pce_core")) + pd.DateOffset(months=1)
    months = list(pd.date_range(first, final, freq="MS"))

    # Gasoline: monthly average pump price, observed or simulated.
    # One simulation covers every pending month so their price paths line up.
    pump = {m: float(v) for m, v in gas.pump_mavg.items()}
    pending = [m for m in [months[0] - pd.DateOffset(months=1), *months] if m not in pump]
    if pending:
        pump.update(gas.month_avg_draws(pending, rng, n))

    overrides = cfg.get("overrides") or {}
    for m in months:
        if not paths.known("cpi_gas_sa", m):
            dlog = np.log(pump[m]) - np.log(pump[m - pd.DateOffset(months=1)])
            nsa, sa = gas.draw_cpi(np.broadcast_to(dlog, (n,)), m, rng, n)
            paths.set("cpi_gas_nsa", m, nsa)
            paths.set("cpi_gas_sa", m, _override(overrides, "cpi_gas_sa", m, sa))
        for b in bridges:
            if paths.known(b.target, m):
                continue
            d = b.draw(paths, m, rng, n)
            paths.set(b.target, m, _override(overrides, b.target, m, d))

    return NowcastResult(asof, paths.sim, levels, models, store.sources)


def _override(ov: dict, var: str, m: pd.Timestamp, draws: np.ndarray) -> np.ndarray:
    alias = {"core_cpi": "cpi_core", "core_pce": "pce_core"}
    spec = None
    for k, v in ov.items():
        if alias.get(k, k) == var:
            spec = (v or {}).get(m.strftime("%Y-%m"))
    if not spec:
        return draws
    mean = np.log1p(spec["mean"] / 100)
    if "sd" in spec:
        return mean + spec["sd"] / 100 * np.random.default_rng(0).standard_normal(len(draws))
    return mean + (draws - draws.mean())


# --------------------------------------------------------------------------
# Mixed-frequency dynamic factor model (default)
# --------------------------------------------------------------------------
def run_dfm(store: DataStore, cfg: dict, asof=None, horizon: int = 0,
            params=None, em_iters: int | None = None):
    """Estimate (or warm-start) the DFM on data known at `asof` and return
    joint posterior draws for every unpublished month. Returns the result and
    the fitted parameters so callers can warm-start the next run."""
    from .models.dfm import MixedFreqDFM

    asof = pd.Timestamp(asof or pd.Timestamp.today().normalize())
    dc = cfg.get("dfm", {})
    sim = cfg.get("simulation", {})
    final = asof.to_period("M").to_timestamp() + pd.DateOffset(months=horizon)
    model = MixedFreqDFM(store, final, start=dc.get("start", "2006-01-01"),
                         halflife_bdays=dc.get("pump_halflife_bdays", 5),
                         exclude=dc.get("exclude", []),
                         seasonal_years=cfg["models"]["gasoline"].get("seasonal_years", 5),
                         overrides=cfg.get("overrides") or {}, cfg=cfg)
    if params is not None and set(params.theta) != {sp.name for sp in model.specs}:
        log.info("series set changed since the cached parameters: full re-estimation")
        params = None
    iters = em_iters if em_iters is not None else dc.get("em_iters_warm" if params else "em_iters", 50)
    params = model.em(params, iters=iters, tol=dc.get("em_tol", 1e-6))
    sm = model.smooth(params)

    targets = {}
    for sp in model.specs:
        if sp.kind != "M" or sp.indicator:
            continue
        last = max(model.published[sp.name])
        months = [m for m in pd.date_range(last + pd.DateOffset(months=1), final, freq="MS")]
        if months:
            targets[sp.name] = months
    n = int(sim.get("draws", 5000))
    rng = np.random.default_rng(sim.get("seed", 7))
    draws = model.draw_targets(params, sm, targets, n, rng)

    # Aggregation layer: energy, headline CPI, headline PCE from component draws.
    from .models.dfm import AGGREGATES, SPECS
    SPEC_NAMES = [sp.name for sp in SPECS if sp.kind == "M"]
    idents = identity_aggregators(cfg)
    comps = {k for ident in idents.values() for k in ident.weights}
    hist = {k: monthly_log_change(store[k], k, cfg)
            for k in set(AGGREGATES) | set(draws) | comps | set(SPEC_NAMES) if k in store}
    paths = Paths(hist)
    paths.sim = {k: dict(v) for k, v in draws.items()}
    levels_all = {k: store[k] for k in hist}
    aggs = {b.target: b for b in block_specs(cfg, set(hist)) if b.target in AGGREGATES}
    agg_summary = {}
    for name in AGGREGATES:
        b = idents[name].fit(hist, levels_all) if name in idents else aggs[name].fit(hist)
        agg_summary[name] = b.summary()
        last = hist[name].index.max()
        for m in pd.date_range(last + pd.DateOffset(months=1), final, freq="MS"):
            d = b.draw(paths, m, rng, n)
            paths.set(name, m, _override(cfg.get("overrides") or {}, name, m, d))
    draws = paths.sim
    levels = {k: store[k] for k in draws if k in store}
    res = NowcastResult(asof, draws, levels, {"dfm": model.summary(params), "aggregation": agg_summary},
                        store.sources)
    return res, params

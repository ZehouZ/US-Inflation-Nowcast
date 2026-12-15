"""Mixed-frequency dynamic factor model on a business-day grid.

State (all in percent: 100 x log prices, 100 x log m/m changes)
-----------------------------------------------------------------
Daily block
  g          log RBOB, random walk                    g_t = g_{t-1} + eta_g
  s          lagged wholesale cost: EWMA of g      s_t = a g_t + (1-a) s_{t-1}
  m          retail margin, random walk             m_t = m_{t-1} + eta_m
             pump_t = c + b s_t + m_t (weekly EIA survey)
  A, P       running mean of s over the current month, and last month's mean
  Am, Pm     the same for m
  h          log Henry Hub, random walk; B, B1, B2 its month-average cumulators
  z          log S&P 500, random walk;  C, C1 its month-average cumulators
Monthly block (moves only on the first business day of a month)
  f, f1      common inflation factor, AR(2) (f1 is its lag); shock variance fixed at 1
  core, shelter, food, es, pce
             idiosyncratic AR(1) components (Banbura-Modugno style, in the state)

Measurement
  Daily prices load on g, h, z with unit loading. Weekly pump prices load on s.
  Monthly series (published on the last business day of the month) load on
  the month-average changes dG = A - P, dM = Am - Pm, dH1 = B1 - B2 (last month's gas),
  dS = C - C1, on f, f1, and on idiosyncratic states. Monthly flows of daily
  data are therefore exact averages over the month's business days, and the
  ragged edge (partial month, missing releases, short history) is just
  missing data in the Kalman filter.

Estimation by EM (Shumway-Stoffer / Banbura-Modugno) with the Durbin-Koopman
state smoother; restricted loadings are estimated series by series.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

STATES = ["g", "s", "A", "P", "m", "Am", "Pm", "h", "B", "B1", "B2", "z", "C", "C1",
          "f", "f1", "core", "shelter", "food", "es", "pce"]
IX = {k: i for i, k in enumerate(STATES)}
NS = len(STATES)
IDIO = ["core", "shelter", "food", "es", "pce"]
NOISES = ["g", "m", "h", "z", "f", *IDIO]
NQ = len(NOISES)

# Regressors as linear combinations of the state.
COMBOS = {"dG": {"A": 1, "P": -1}, "dM": {"Am": 1, "Pm": -1}, "dH1": {"B1": 1, "B2": -1}, "dS": {"C": 1, "C1": -1}}


def regvec(name: str) -> np.ndarray:
    v = np.zeros(NS)
    for k, c in COMBOS.get(name, {name: 1}).items():
        v[IX[k]] = c
    return v


@dataclass
class SeriesSpec:
    name: str                     # key in the data store
    kind: str                     # D, W or M
    free: list[str]               # regressors with estimated loadings
    fixed: dict[str, float] = field(default_factory=dict)
    cov: list[str] = field(default_factory=lambda: ["const"])
    r_fixed: float | None = None  # fixed measurement variance (None = estimate)
    indicator: bool = False       # extra information only, never a target


SPECS = [
    SeriesSpec("rbob", "D", [], {"g": 1}, [], 1e-4),
    SeriesSpec("henry_hub", "D", [], {"h": 1}, [], 1e-4),
    SeriesSpec("spx", "D", [], {"z": 1}, [], 1e-4),
    SeriesSpec("retail_gas", "W", ["s"], {"m": 1}),
    SeriesSpec("cpi_gas_sa", "M", ["dG", "dM"], cov=["const", "seas"]),
    SeriesSpec("cpi_energy_services", "M", ["dH1"], {"es": 1}, r_fixed=1e-3),
    SeriesSpec("cpi_food", "M", ["f", "f1"], {"food": 1}, r_fixed=1e-3),
    SeriesSpec("cpi_shelter", "M", ["f", "f1"], {"shelter": 1}, r_fixed=1e-3),
    SeriesSpec("cpi_core", "M", ["f", "f1", "shelter"], {"core": 1}, ["const", "jan"], 1e-3),
    SeriesSpec("cpi_median", "M", ["f", "f1", "shelter"]),
    SeriesSpec("pce_core", "M", ["f", "f1", "core", "shelter", "dS"], {"pce": 1}, ["const", "jan"], 1e-3),
]
# Energy, headline CPI and headline PCE are near-exact weighted sums of the
# components above. Measuring them inside the filter with tiny noise forces
# every component's measurement error into the latent states (it bends the
# retail-margin path, for one), so they are built afterwards from the joint
# component draws by an estimated aggregation identity (see engine.run_dfm).
AGGREGATES = ["cpi_energy", "cpi", "pce"]


@dataclass
class Params:
    alpha: float
    q: np.ndarray                 # noise variances, order NOISES
    phi: np.ndarray               # AR(2) for f
    rho: np.ndarray               # AR(1) for idiosyncratic states, order IDIO
    theta: dict[str, np.ndarray]  # per series: [cov coefs, free loadings]
    r: dict[str, float]


class MixedFreqDFM:
    def __init__(self, store, final_month: pd.Timestamp, start: str = "2006-01-01",
                 halflife_bdays: float = 5.0, exclude: list | None = None,
                 seasonal_years: int = 5, overrides: dict | None = None, cfg: dict | None = None):
        self.final_month = final_month
        self.cfg = cfg or {}
        self.specs = [s for s in SPECS if s.name in store]
        if not self.cfg.get("spx_in_core_pce", False):
            # BEA's 2026 annual update cut the PPI link from equities to
            # portfolio-management prices; core PCE no longer loads on the S&P.
            self.specs = [SeriesSpec(**{**sp.__dict__, "free": [r for r in sp.free if r != "dS"]})
                          for sp in self.specs]
        dc = self.cfg.get("dfm", {})
        blocks = set(dc.get("use_blocks") or [])
        self.ind_src = {}
        for name, ic in (dc.get("indicators") or {}).items():
            src = ic.get("series", name)
            if ic.get("block") in blocks and src in store and len(store[src].dropna()) > 24:
                self.specs.append(SeriesSpec(name, "M", list(ic["loads"]), indicator=True))
                self.ind_src[name] = src
        need = {"rbob", "retail_gas", "cpi_gas_sa", "cpi_core", "pce_core"}
        missing = need - {s.name for s in self.specs}
        if missing:
            raise ValueError(f"DFM needs series: {sorted(missing)}")
        self._grid(pd.Timestamp(start), final_month + pd.offsets.MonthEnd(0))
        self._seasonal(store, seasonal_years)
        self._observations(store, exclude or [])
        self._apply_overrides(overrides or {})
        self.alpha = 1 - 0.5 ** (1 / halflife_bdays)

    # ------------------------------------------------------------------ data
    def _grid(self, start, end):
        days = pd.bdate_range(start, end)
        per = days.to_period("M")
        k = pd.Series(1, index=days).groupby(per).cumsum().to_numpy()
        n = pd.Series(1, index=days).groupby(per).transform("size").to_numpy()
        self.days, self.k, self.n = days, k, n
        self.month_end_ix = {p.to_timestamp(): int(np.flatnonzero(per == p)[-1]) for p in per.unique()}

    def _seasonal(self, store, years):
        if "cpi_gas_nsa" in store:
            d = 100 * (np.log(store["cpi_gas_nsa"]).diff() - np.log(store["cpi_gas_sa"]).diff()).dropna()
            d = d[d.index >= d.index.max() - pd.DateOffset(years=years)]
            self.seas = d.groupby(d.index.month).mean().reindex(range(1, 13)).fillna(0)
        else:
            self.seas = pd.Series(0.0, index=range(1, 13))

    def _cov(self, spec, t):
        m = self.days[t].month
        return np.array([{"const": 1.0, "seas": self.seas[m], "jan": float(m == 1)}[c] for c in spec.cov])

    def _observations(self, store, exclude):
        T, J = len(self.days), len(self.specs)
        Y = np.full((T, J), np.nan)
        pos = pd.Series(np.arange(T), index=self.days)
        self.published = {}
        for j, sp in enumerate(self.specs):
            if sp.indicator:
                s = store[self.ind_src[sp.name]]
            else:
                s = store[sp.name].dropna()
            if sp.kind in ("D", "W"):
                x = 100 * np.log(s[(s.index >= self.days[0]) & (s.index <= self.days[-1])])
                # weekend-dated prints go to the next business day
                ix = pos.reindex(x.index, method="bfill") if sp.kind == "W" else pos.reindex(x.index)
                ok = ix.notna().to_numpy()
                Y[ix[ok].astype(int).to_numpy(), j] = x.to_numpy()[ok]
            elif sp.indicator:
                from ..engine import indicator_series
                x = indicator_series(s, sp.name, self.cfg)
                x = x[(x.index >= self.days[0]) & (x.index <= self.final_month)]
                ok = ~x.index.to_series().apply(lambda m: any(
                    pd.Timestamp(a) <= m <= pd.Timestamp(b) for a, b in exclude)).to_numpy()
                mu, sd = x[ok].mean(), x[ok].std()
                x = (x - mu) / (sd if sd > 0 else 1.0)  # standardized
                self.published[sp.name] = set(x.index)
                for m, v in x.items():
                    if m in self.month_end_ix and not any(pd.Timestamp(a) <= m <= pd.Timestamp(b)
                                                          for a, b in exclude):
                        Y[self.month_end_ix[m], j] = v
            else:
                from ..engine import monthly_log_change
                x = 100 * monthly_log_change(s, sp.name, self.cfg)
                self.published[sp.name] = set(x.index)
                for m, v in x.items():
                    if m in self.month_end_ix and not any(pd.Timestamp(a) <= m <= pd.Timestamp(b)
                                                          for a, b in exclude):
                        Y[self.month_end_ix[m], j] = v
        self.Y = Y
        self.H_override: dict[tuple[int, int], float] = {}
        self.col = {sp.name: j for j, sp in enumerate(self.specs)}

    def _apply_overrides(self, ov):
        """Trader judgement enters as an extra observation: the filter then
        updates every series that shares a state with it."""
        alias = {"core_cpi": "cpi_core", "core_pce": "pce_core"}
        self.Y_est = self.Y.copy()  # EM never sees overrides
        for k, months in ov.items():
            name = alias.get(k, k)
            if name not in self.col:
                continue
            for m, spec in (months or {}).items():
                t = self.month_end_ix.get(pd.Timestamp(m + "-01"))
                if t is None:
                    continue
                self.Y[t, self.col[name]] = 100 * math.log1p(spec["mean"] / 100)
                self.H_override[(t, self.col[name])] = (spec.get("sd", 0.01)) ** 2

    # ------------------------------------------------------------ parameters
    def init_params(self) -> Params:
        theta, r = {}, {}
        for j, sp in enumerate(self.specs):
            y = self.Y_est[:, j]
            v = np.nanvar(y) if np.isfinite(y).sum() > 2 else 1.0
            th = np.zeros(len(sp.cov) + len(sp.free))
            if "const" in sp.cov:
                th[sp.cov.index("const")] = np.nanmean(y) if sp.kind == "M" else 0.0
            for i, reg in enumerate(sp.free):
                th[len(sp.cov) + i] = {"dG": 1.0, "dH1": 0.1, "dS": 0.05, "s": 1.0}.get(reg, 0.1)
            if sp.kind == "W":  # pump on s: start from weekly changes vs the EWMA of RBOB
                g = pd.Series(self.Y_est[:, self.col["rbob"]]).ffill()
                sv = g.ewm(alpha=self.alpha, adjust=False).mean().to_numpy()
                ok = np.flatnonzero(np.isfinite(y) & np.isfinite(sv))
                dy, ds = np.diff(y[ok]), np.diff(sv[ok])
                b = float(np.clip(np.cov(dy, ds)[0, 1] / np.var(ds), 0.2, 1.2)) if ok.size > 20 else 0.6
                th[len(sp.cov)] = b
                th[0] = float(np.mean(y[ok] - b * sv[ok])) if ok.size else 0.0
            theta[sp.name] = th
            r[sp.name] = sp.r_fixed if sp.r_fixed is not None else 0.5 * v
        q = np.ones(NQ)
        dg = np.diff(self.Y_est[:, self.col["rbob"]])
        q[NOISES.index("g")] = np.nanvar(dg) if np.isfinite(dg).sum() > 10 else 4.0
        q[NOISES.index("m")] = 0.05
        for nm, ser in (("h", "henry_hub"), ("z", "spx")):
            if ser in self.col:
                d = np.diff(self.Y_est[:, self.col[ser]])
                q[NOISES.index(nm)] = np.nanvar(d) if np.isfinite(d).sum() > 10 else 1.0
        q[NOISES.index("f")] = 1.0
        for nm in IDIO:
            q[NOISES.index(nm)] = 0.01
        return Params(self.alpha, q, np.array([0.5, 0.2]), np.full(len(IDIO), 0.3), theta, r)

    def _system(self, p: Params):
        """Measurement matrices per series and transition matrices per day type."""
        Z = np.zeros((len(self.specs), NS))
        for j, sp in enumerate(self.specs):
            th = p.theta[sp.name]
            for i, reg in enumerate(sp.free):
                Z[j] += th[len(sp.cov) + i] * regvec(reg)
            for reg, c in sp.fixed.items():
                Z[j] += c * regvec(reg)
        self.Z = Z
        self.D = np.array([[p.theta[sp.name][:len(sp.cov)] @ self._cov(sp, t) if sp.cov else 0.0
                            for j, sp in enumerate(self.specs)] for t in range(len(self.days))])
        self.R = np.array([p.r[sp.name] for sp in self.specs])
        self._trans_cache = {}
        self._p = p

    def _transition(self, k: int, n: int):
        """Transition into a day that is the k-th of n business days of its month."""
        key = (k, n)
        if key in self._trans_cache:
            return self._trans_cache[key]
        p, a = self._p, self._p.alpha
        T0, R0 = np.eye(NS), np.zeros((NS, NQ))
        ig, is_, ih, iz = IX["g"], IX["s"], IX["h"], IX["z"]
        R0[ig, NOISES.index("g")] = 1
        T0[is_] = 0
        T0[is_, ig], T0[is_, is_] = a, 1 - a
        R0[is_, NOISES.index("g")] = a
        R0[IX["m"], NOISES.index("m")] = 1
        R0[ih, NOISES.index("h")] = 1
        R0[iz, NOISES.index("z")] = 1
        if k == 1:  # month start: monthly states move
            f, f1 = IX["f"], IX["f1"]
            T0[f] = 0
            T0[f, f], T0[f, f1] = p.phi
            T0[f1] = 0
            T0[f1, f] = 1
            R0[f, NOISES.index("f")] = 1
            for nm, rho in zip(IDIO, p.rho):
                T0[IX[nm], IX[nm]] = rho
                R0[IX[nm], NOISES.index(nm)] = 1
        T, Rm = T0.copy(), R0.copy()
        for src, cur, prevs in (("s", "A", ["P"]), ("m", "Am", ["Pm"]), ("h", "B", ["B1", "B2"]), ("z", "C", ["C1"])):
            c = IX[cur]
            if k == 1:
                chain = [cur, *prevs]
                for hi, lo in reversed(list(zip(chain[1:], chain[:-1]))):
                    T[IX[hi]] = 0
                    T[IX[hi], IX[lo]] = 1
                    Rm[IX[hi]] = 0
                T[c], Rm[c] = T0[IX[src]], R0[IX[src]]
            else:
                w = (k - 1) / k
                T[c] = w * np.eye(NS)[c] + T0[IX[src]] / k
                Rm[c] = R0[IX[src]] / k
        RQR = Rm @ np.diag(p.q) @ Rm.T
        self._trans_cache[key] = (T, Rm, RQR)
        return self._trans_cache[key]

    def _a1(self):
        a, P = np.zeros(NS), np.eye(NS)
        for st, ser, group in (("g", "rbob", ["g", "s", "A", "P"]), ("h", "henry_hub", ["h", "B", "B1", "B2"]),
                               ("z", "spx", ["z", "C", "C1"])):
            y = self.Y[:, self.col[ser]] if ser in self.col else np.array([np.nan])
            first = y[np.isfinite(y)][0] if np.isfinite(y).any() else 0.0
            for g in group:
                a[IX[g]] = first
                P[IX[g], IX[g]] = 1e2 if np.isfinite(y[:30]).any() else 1e6
        for g in ("m", "Am", "Pm"):
            P[IX[g], IX[g]] = 1e2
        return a, P

    # ---------------------------------------------------- filter + smoother
    def smooth(self, p: Params, Y: np.ndarray | None = None, keep_tail: int | None = None):
        Y = self.Y if Y is None else Y
        self._system(p)
        Tn = len(self.days)
        a, P = self._a1()
        ap = np.zeros((Tn, NS)); Pp = np.zeros((Tn, NS, NS)); L = np.zeros((Tn, NS, NS))
        obs_l, v_l, Fi_l = [None] * Tn, [None] * Tn, [None] * Tn
        ll = 0.0
        for t in range(Tn):
            ap[t], Pp[t] = a, P
            Tt = self._transition(self.k[t + 1], self.n[t + 1])[0] if t + 1 < Tn else np.eye(NS)
            RQR = self._transition(self.k[t + 1], self.n[t + 1])[2] if t + 1 < Tn else 0
            obs = np.flatnonzero(np.isfinite(Y[t]))
            if obs.size:
                Zt = self.Z[obs]
                H = self.R[obs].copy()
                for i, j in enumerate(obs):
                    H[i] = self.H_override.get((t, j), H[i]) if Y is self.Y else H[i]
                v = Y[t, obs] - self.D[t, obs] - Zt @ a
                PZ = P @ Zt.T
                F = Zt @ PZ + np.diag(H)
                Fi = np.linalg.inv(F)
                M = PZ @ Fi
                a_u, P_u = a + M @ v, P - M @ PZ.T
                L[t] = Tt - Tt @ M @ Zt
                obs_l[t], v_l[t], Fi_l[t] = obs, v, Fi
                sign, logdet = np.linalg.slogdet(F)
                ll -= 0.5 * (logdet + v @ Fi @ v + obs.size * math.log(2 * math.pi))
            else:
                a_u, P_u = a, P
                L[t] = Tt
            a = Tt @ a_u
            P = Tt @ P_u @ Tt.T + RQR
            P = 0.5 * (P + P.T)
        # Durbin-Koopman backward recursion
        xs = np.zeros((Tn, NS)); V = np.zeros((Tn, NS, NS)); Nprev = np.zeros((Tn, NS, NS))
        r, N = np.zeros(NS), np.zeros((NS, NS))
        for t in range(Tn - 1, -1, -1):
            if obs_l[t] is not None:
                Zt = self.Z[obs_l[t]]
                ZF = Zt.T @ Fi_l[t]
                r = ZF @ v_l[t] + L[t].T @ r
                N = ZF @ Zt + L[t].T @ N @ L[t]
            else:
                r = L[t].T @ r
                N = L[t].T @ N @ L[t]
            Nprev[t] = N
            xs[t] = ap[t] + Pp[t] @ r
            V[t] = Pp[t] - Pp[t] @ N @ Pp[t]
        return dict(xs=xs, V=V, Pp=Pp, L=L, Nprev=Nprev, ll=ll)

    def lag_cov(self, sm, t):
        """Cov(x_t, x_{t+1} | all data)."""
        return sm["Pp"][t] @ sm["L"][t].T @ (np.eye(NS) - sm["Nprev"][t + 1] @ sm["Pp"][t + 1])

    # ------------------------------------------------------------------- EM
    def em(self, p: Params | None = None, iters: int = 50, tol: float = 1e-6) -> Params:
        p = p or self.init_params()
        prev, it = -np.inf, -1
        if iters <= 0:
            self.loglik, self.iters = self.smooth(p, self.Y_est)["ll"], 0
            return p
        for it in range(iters):
            sm = self.smooth(p, self.Y_est)
            p = self._mstep(p, sm)
            log.info("EM %d loglik %.2f", it, sm["ll"])
            if abs(sm["ll"] - prev) < tol * abs(sm["ll"]):
                break
            prev = sm["ll"]
        self.loglik, self.iters = sm["ll"], it + 1
        return p

    def _mstep(self, p: Params, sm) -> Params:
        xs, V = sm["xs"], sm["V"]
        Tn = len(self.days)
        Exx = lambda t: V[t] + np.outer(xs[t], xs[t])  # noqa: E731
        theta, r = dict(p.theta), dict(p.r)
        # measurement
        for j, sp in enumerate(self.specs):
            ts = np.flatnonzero(np.isfinite(self.Y_est[:, j]))
            if ts.size == 0 or (not sp.free and not sp.cov):
                continue
            Sf = np.array([regvec(x) for x in sp.free]).reshape(len(sp.free), NS)
            zfix = sum((c * regvec(x) for x, c in sp.fixed.items()), np.zeros(NS))
            nc, nf = len(sp.cov), len(sp.free)
            A = np.zeros((nc + nf, nc + nf)); b = np.zeros(nc + nf)
            for t in ts:
                d, y, E = self._cov(sp, t), self.Y_est[t, j], Exx(t)
                Ex = xs[t]
                Euu = np.block([[np.outer(d, d), np.outer(d, Sf @ Ex)],
                                [np.outer(Sf @ Ex, d), Sf @ E @ Sf.T]])
                Eu = np.concatenate([d, Sf @ Ex])
                Eu_fix = np.concatenate([d * (zfix @ Ex), Sf @ E @ zfix])
                A += Euu
                b += y * Eu - Eu_fix
            th = np.linalg.solve(A + 1e-8 * np.eye(len(b)), b)
            theta[sp.name] = th
            if sp.r_fixed is None:
                full = np.vstack([Sf, zfix]) if nf else zfix[None, :]
                coef_s = np.concatenate([th[nc:], [1.0]]) if nf else np.array([1.0])
                zrow = coef_s @ full
                ss = 0.0
                for t in ts:
                    d, y, E = self._cov(sp, t), self.Y_est[t, j], Exx(t)
                    mu = th[:nc] @ d + zrow @ xs[t]
                    ss += (y - mu) ** 2 + zrow @ V[t] @ zrow
                r[sp.name] = max(ss / ts.size, 1e-6)
        # transition: daily random walks and the margin shock
        q = p.q.copy()
        a = p.alpha
        # each daily shock as u'x_t + w'x_{t-1}
        combos = {}
        for nm, ca, cb in (("g", {"g": 1}, {"g": -1}), ("h", {"h": 1}, {"h": -1}), ("z", {"z": 1}, {"z": -1}),
                           ("m", {"m": 1}, {"m": -1})):
            u, w = np.zeros(NS), np.zeros(NS)
            for k_, c_ in ca.items():
                u[IX[k_]] += c_
            for k_, c_ in cb.items():
                w[IX[k_]] += c_
            combos[nm] = (u, w)
        acc = {nm: 0.0 for nm in combos}
        fi = [IX["f"], IX["f1"]]
        ii = [IX[nm] for nm in IDIO]
        Mxx = np.zeros((2, 2)); Mxy = np.zeros(2); Myy = 0.0
        Ixx = np.zeros(len(IDIO)); Ixy = np.zeros(len(IDIO)); Iyy = np.zeros(len(IDIO))
        nmonths = 0
        for t in range(1, Tn):
            C = self.lag_cov(sm, t - 1)  # Cov(x_{t-1}, x_t)
            E1, E0 = Exx(t), Exx(t - 1)
            E01 = C + np.outer(xs[t - 1], xs[t])  # E[x_{t-1} x_t']
            for nm, (u, w) in combos.items():
                acc[nm] += u @ E1 @ u + w @ E0 @ w + 2 * w @ E01 @ u
            if self.k[t] == 1:
                nmonths += 1
                Mxx += E0[np.ix_(fi, fi)]
                Mxy += E01[fi, IX["f"]]
                Myy += E1[IX["f"], IX["f"]]
                Ixx += E0[ii, ii]; Ixy += E01[ii, ii]; Iyy += E1[ii, ii]
        cnt = Tn - 1
        for nm in ("g", "m", "h", "z"):
            q[NOISES.index(nm)] = max(acc[nm] / cnt, 1e-8)
        phi = np.linalg.solve(Mxx, Mxy)
        # keep AR(2) stationary
        if np.max(np.abs(np.roots([1, -phi[0], -phi[1]]))) >= 0.98:
            phi = p.phi
        rho = np.clip(Ixy / Ixx, -0.95, 0.98)
        nm_ = nmonths
        for i, nm in enumerate(IDIO):
            q[NOISES.index(nm)] = max((Iyy[i] - rho[i] * Ixy[i]) / nm_, 1e-6)
        q[NOISES.index("f")] = 1.0  # scale normalization
        return Params(p.alpha, q, phi, rho, theta, r)

    # ----------------------------------------------------------- nowcasting
    def joint_states(self, sm, taus: list[int]):
        """Joint smoothed mean and covariance of the state at days `taus`."""
        taus = sorted(taus)
        K = len(taus)
        mean = np.concatenate([sm["xs"][t] for t in taus])
        cov = np.zeros((K * NS, K * NS))
        for i, ti in enumerate(taus):
            cov[i * NS:(i + 1) * NS, i * NS:(i + 1) * NS] = sm["V"][ti]
            prod = sm["Pp"][ti]
            t = ti
            for j in range(i + 1, K):
                while t < taus[j]:
                    prod = prod @ sm["L"][t].T
                    t += 1
                c = prod @ (np.eye(NS) - sm["Nprev"][taus[j]] @ sm["Pp"][taus[j]])
                cov[i * NS:(i + 1) * NS, j * NS:(j + 1) * NS] = c
                cov[j * NS:(j + 1) * NS, i * NS:(i + 1) * NS] = c.T
        return taus, mean, cov

    def draw_targets(self, p: Params, sm, targets: dict[str, list[pd.Timestamp]], n: int, rng):
        """Joint posterior draws of every unpublished (series, month), in
        decimal log m/m, from the joint smoothed distribution of the states."""
        self._system(p)
        taus = sorted({self.month_end_ix[m] for ms in targets.values() for m in ms})
        taus, mean, cov = self.joint_states(sm, taus)
        w, U = np.linalg.eigh(0.5 * (cov + cov.T))
        X = mean + (rng.standard_normal((n, len(w))) * np.sqrt(np.clip(w, 0, None))) @ U.T
        out = {}
        for name, months in targets.items():
            j = self.col[name]
            sp = self.specs[j]
            for m in months:
                t = self.month_end_ix[m]
                b = taus.index(t)
                x = X[:, b * NS:(b + 1) * NS]
                y = self.D[t, j] + x @ self.Z[j] + math.sqrt(self.R[j]) * rng.standard_normal(n)
                out.setdefault(name, {})[m] = y / 100
        return out

    def summary(self, p: Params) -> dict:
        s = {"loglik": round(float(self.loglik), 1), "em_iters": self.iters,
             "factor_ar": [round(float(x), 3) for x in p.phi],
             "idio_ar": {nm: round(float(r), 3) for nm, r in zip(IDIO, p.rho)},
             "daily_vol_pct": {nm: round(float(np.sqrt(p.q[NOISES.index(nm)])), 2) for nm in ("g", "h", "z")},
             "pump_margin_shock_sd": round(float(np.sqrt(p.q[NOISES.index("m")])), 3),
             "seasonal_gas_pct": {int(k): round(float(v), 2) for k, v in self.seas.items()}}
        for sp in self.specs:
            if sp.kind == "M" or sp.kind == "W":
                th = p.theta[sp.name]
                s[sp.name] = {"coef": {c: round(float(v), 3) for c, v in zip(sp.cov + sp.free, th)},
                              "fixed": sp.fixed, "meas_sd": round(float(np.sqrt(p.r[sp.name])), 3)}
        return s

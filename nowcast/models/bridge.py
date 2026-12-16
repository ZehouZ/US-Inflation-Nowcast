"""Monthly bridge equations with ridge shrinkage and residual bootstrap.

All monthly variables are log month-on-month changes (decimal). A month's
value is either a float (published) or an array of Monte Carlo draws (being
nowcast), so uncertainty in a lagged or contemporaneous regressor flows
through to the target automatically."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Value = float | np.ndarray


def _is_month(var: str) -> bool:
    """Month-of-year dummy feature: 'm01' .. 'm12'."""
    return len(var) == 3 and var[0] == "m" and var[1:].isdigit()


class Paths:
    """Published history plus simulated draws for unpublished months."""

    def __init__(self, hist: dict[str, pd.Series]):
        self.hist = hist
        self.sim: dict[str, dict[pd.Timestamp, np.ndarray]] = {}

    def known(self, var: str, month: pd.Timestamp) -> bool:
        s = self.hist.get(var)
        return s is not None and month in s.index and np.isfinite(s[month])

    def get(self, var: str, month: pd.Timestamp) -> Value:
        if month in self.sim.get(var, {}):
            return self.sim[var][month]
        if self.known(var, month):
            return float(self.hist[var][month])
        # interior gap (a data break such as Oct/Nov 2025): only reached when a
        # lagged regressor points at it, so interpolate the published changes
        s = self.hist.get(var)
        if s is not None and len(s.dropna()) and s.dropna().index[0] < month < s.dropna().index[-1]:
            full = s.reindex(s.index.union([month])).sort_index()
            return float(full.interpolate(method="time")[month])
        raise KeyError(f"{var} {month:%Y-%m} neither published nor simulated")

    def set(self, var: str, month: pd.Timestamp, draws: np.ndarray) -> None:
        self.sim.setdefault(var, {})[month] = draws


@dataclass
class Bridge:
    """y_t = b0 + sum_j b_j * x_{j, t-lag_j} + e_t  ;  features: (var, lag).
    Special vars: 'jan' (January dummy, for residual seasonality)."""

    target: str
    features: list[tuple[str, int]]
    window_months: int = 180
    ridge: float = 0.0
    exclude: list = field(default_factory=list)
    beta: np.ndarray | None = None
    resid: np.ndarray | None = None
    nobs: int = 0

    def _design(self, hist: dict[str, pd.Series], idx: pd.DatetimeIndex) -> pd.DataFrame:
        cols = {"const": pd.Series(1.0, index=idx)}
        for var, lag in self.features:
            if var == "jan":
                cols["jan"] = pd.Series((idx.month == 1).astype(float), index=idx)
            elif _is_month(var):
                cols[var] = pd.Series((idx.month == int(var[1:])).astype(float), index=idx)
            else:
                s = hist[var].reindex(pd.date_range(idx.min() - pd.DateOffset(months=lag + 1),
                                                    idx.max(), freq="MS"))
                cols[f"{var}_l{lag}"] = s.shift(lag).reindex(idx)
        return pd.DataFrame(cols)

    def fit(self, hist: dict[str, pd.Series]) -> "Bridge":
        # first-release target when the engine supplies one (fit_first_release)
        y = hist.get(f"{self.target}__first", hist[self.target]).dropna()
        X = self._design(hist, y.index)
        df = pd.concat([y.rename("y"), X], axis=1).dropna()
        for a, b in self.exclude:
            df = df[(df.index < pd.Timestamp(a)) | (df.index > pd.Timestamp(b))]
        df = df.iloc[-self.window_months:]
        if len(df) < X.shape[1] + 12:
            raise ValueError(f"{self.target}: only {len(df)} usable months")
        Xm, yv = df.drop(columns="y").to_numpy(), df["y"].to_numpy()
        n = len(yv)
        pen = np.zeros(Xm.shape[1])
        if self.ridge:
            v = Xm.var(axis=0)
            slope = np.array([c not in ("const", "jan") and not _is_month(c) for c in df.columns[1:]])
            pen[slope] = self.ridge * n * v[slope] / 10  # mild: λ=1 ≈ shrink ~10%
        self.beta = np.linalg.solve(Xm.T @ Xm + np.diag(pen), Xm.T @ yv)
        self.resid = yv - Xm @ self.beta
        self.nobs = n
        self.columns = list(df.columns[1:])
        return self

    @property
    def sigma(self) -> float:
        return float(self.resid.std(ddof=len(self.beta)))

    def mean(self, paths: Paths, month: pd.Timestamp) -> Value:
        m = self.beta[0]
        for b, (var, lag) in zip(self.beta[1:], self.features):
            if var == "jan":
                m = m + b * float(month.month == 1)
            elif _is_month(var):
                m = m + b * float(month.month == int(var[1:]))
            else:
                m = m + b * paths.get(var, month - pd.DateOffset(months=lag))
        return m

    def draw(self, paths: Paths, month: pd.Timestamp, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.mean(paths, month) + rng.choice(self.resid, size=n, replace=True)

    def summary(self) -> dict:
        return {"target": self.target, "nobs": self.nobs, "sigma_bp": round(1e4 * self.sigma, 2),
                "coef": {c: round(float(b), 4) for c, b in zip(self.columns, self.beta)}}

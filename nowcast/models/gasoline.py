"""Gasoline CPI from daily wholesale futures and weekly pump prices.

1. Pump prices (EIA weekly) are interpolated to a daily path.
2. Past the last pump survey, the daily pump price is extrapolated from
   wholesale gasoline (RBOB) through an exponential lag:
       pump_d = pump_L + k * (E_d - E_L),  E = EWMA(RBOB, half-life h)
   k (pass-through, $/$) is estimated on weekly data.
3. Days after the last RBOB print are simulated as a driftless random walk
   with recent realized vol, so the month's average carries the right
   uncertainty: wide early in the month, near zero at month end.
4. CPI gasoline NSA log m/m is bridged on the log change in monthly average
   pump price; the SA reading subtracts a seasonal factor averaged over
   the last few years for that calendar month."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _daily_calendar(s: pd.Series) -> pd.Series:
    return s.resample("D").last().ffill()


@dataclass
class GasolineModel:
    halflife: float = 7.0
    seasonal_years: int = 5
    window_months: int = 180
    vol_window: int = 60

    def fit(self, retail_w: pd.Series, rbob_d: pd.Series | None,
            gas_nsa_mm: pd.Series, gas_sa_mm: pd.Series) -> "GasolineModel":
        self.retail_w = retail_w.dropna()
        self.L = self.retail_w.index[-1]
        self.pump_daily = self.retail_w.resample("D").interpolate("time")

        # Monthly average pump price over complete months.
        mavg = self.pump_daily.groupby(self.pump_daily.index.to_period("M")).mean()
        mavg.index = mavg.index.to_timestamp()
        # The month holding L is complete only if L is its last day.
        last_full = (self.L + pd.Timedelta(days=1)).to_period("M").to_timestamp() - pd.DateOffset(months=1)
        self.pump_mavg = mavg[mavg.index <= last_full]
        dlog_pump = np.log(self.pump_mavg).diff()

        # Bridge: CPI gasoline NSA on pump price.
        df = pd.concat([gas_nsa_mm.rename("y"), dlog_pump.rename("x")], axis=1, sort=True).dropna()
        df = df.iloc[-self.window_months:]
        X = np.column_stack([np.ones(len(df)), df["x"]])
        self.beta = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
        self.resid = df["y"].to_numpy() - X @ self.beta

        # Seasonal factor: NSA minus SA log m/m by calendar month.
        d = (gas_nsa_mm - gas_sa_mm).dropna()
        d = d[d.index >= d.index.max() - pd.DateOffset(years=self.seasonal_years)]
        self.seasonal = d.groupby(d.index.month).mean()

        # Pass-through from wholesale.
        self.has_rbob = rbob_d is not None and len(rbob_d.dropna()) > 100
        if self.has_rbob:
            self.rbob = rbob_d.dropna()
            self.D = self.rbob.index[-1]
            cal = _daily_calendar(self.rbob)
            self.E = cal.ewm(halflife=self.halflife, adjust=False).mean()
            w = pd.concat([self.retail_w.rename("p"), self.E.rename("e")], axis=1, join="inner").dropna()
            w = w.iloc[-520:]  # ~10y of weekly data
            dw = w.diff().dropna()
            Xk = np.column_stack([np.ones(len(dw)), dw["e"]])
            self.k = float(np.clip(np.linalg.lstsq(Xk, dw["p"].to_numpy(), rcond=None)[0][1], 0.3, 1.5))
            lr = np.log(self.rbob).diff().dropna().iloc[-self.vol_window:]
            self.sigma_cal = float(lr.std() * np.sqrt(5 / 7))
        return self

    def _sim_E(self, days: pd.DatetimeIndex, rng, n) -> dict:
        """EWMA of RBOB for each day in `days`: scalar if observed, draws if not."""
        out, alpha = {}, 1 - 0.5 ** (1 / self.halflife)
        e_prev, x_prev = float(self.E.iloc[-1]), float(self.rbob.iloc[-1])
        logx = np.full(n, np.log(x_prev))
        for d in days:
            if d <= self.D:
                out[d] = float(self.E.get(d, self.E.iloc[-1]))
                continue
            logx = logx + self.sigma_cal * rng.standard_normal(n) - 0.5 * self.sigma_cal ** 2
            e_prev = alpha * np.exp(logx) + (1 - alpha) * e_prev
            out[d] = e_prev
        return out

    def month_avg_draws(self, months: list[pd.Timestamp], rng, n) -> dict[pd.Timestamp, np.ndarray]:
        """Draws of the monthly average pump price for months not yet complete."""
        end = months[-1] + pd.offsets.MonthEnd(0)
        future = pd.date_range(self.L + pd.Timedelta(days=1), end, freq="D")
        pump_L = float(self.retail_w.iloc[-1])
        if self.has_rbob and len(future):
            E = self._sim_E(future, rng, n)
            E_L = float(self.E.get(self.L, self.E.asof(self.L)))
            ext = {d: pump_L + self.k * (E[d] - E_L) for d in future}
        else:
            ext = {d: pump_L for d in future}
        out = {}
        for m in months:
            days = pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="D")
            vals = [self.pump_daily[d] if d <= self.L else ext[d] for d in days]
            out[m] = np.mean(np.broadcast_arrays(*vals, np.zeros(n))[:-1], axis=0)
        return out

    def draw_cpi(self, dlog_pump: np.ndarray, month: pd.Timestamp, rng, n):
        nsa = self.beta[0] + self.beta[1] * dlog_pump + rng.choice(self.resid, size=n)
        sa = nsa - float(self.seasonal.get(month.month, 0.0))
        return nsa, sa

    def summary(self) -> dict:
        s = {"bridge_const_bp": round(1e4 * self.beta[0], 2), "bridge_slope": round(float(self.beta[1]), 3),
             "sigma_bp": round(1e4 * float(self.resid.std()), 1), "last_pump_survey": str(self.L.date())}
        if self.has_rbob:
            s.update(passthrough_k=round(self.k, 3), last_rbob=str(self.D.date()),
                     rbob_daily_vol_pct=round(100 * self.sigma_cal * np.sqrt(7 / 5), 2))
        return s

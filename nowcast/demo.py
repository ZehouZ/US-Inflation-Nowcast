"""Synthetic data with the same shape as the live feeds, for tests and for
trying the pipeline without API keys. Numbers are made up."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data.store import DataStore


END = "2027-06-30"  # paths are simulated to here, then cut at `asof`


def make_store(asof="2026-12-14", start="2008-01-01", seed=0, truth: bool = False) -> DataStore:
    """`truth=True` returns the full simulated monthly paths, for scoring."""
    rng = np.random.default_rng(seed)
    asof = pd.Timestamp(asof)
    days = pd.bdate_range(start, END)
    months = pd.date_range(start, END, freq="MS")

    def gbm(x0, vol, n):
        return x0 * np.exp(np.cumsum(vol * rng.standard_normal(n)))

    # wholesale gasoline: mean-reverting in logs around $2.2/gal, ~2.2% daily vol
    lr = np.zeros(len(days))
    for t in range(1, len(days)):
        lr[t] = 0.997 * lr[t - 1] + 0.022 * rng.standard_normal()
    rbob = pd.Series(2.2 * np.exp(lr), index=days)
    hh = pd.Series(gbm(3.0, 0.035, len(days)), index=days)
    spx = pd.Series(gbm(1300, 0.011, len(days)) * np.exp(0.0003 * np.arange(len(days))), index=days)
    wti = rbob * 35

    cal = rbob.resample("D").last().ffill()
    margin = 1.0 + np.cumsum(0.004 * rng.standard_normal(len(cal)))  # slow-moving retail margin
    pump_d = margin + cal.ewm(halflife=7, adjust=False).mean()
    mondays = pump_d.index[pump_d.index.weekday == 0]
    retail = pump_d[mondays] + 0.01 * rng.standard_normal(len(mondays))

    pump_m = pump_d.groupby(pump_d.index.to_period("M")).mean()
    pump_m.index = pump_m.index.to_timestamp()
    seas = dict(zip(range(1, 13), [-0.02, 0.01, 0.04, 0.03, 0.02, 0.0, -0.005, -0.01, -0.02, -0.02, -0.015, -0.01]))
    seas = {k: v - np.mean(list(seas.values())) for k, v in seas.items()}
    gas_nsa = (np.log(pump_m).diff() * 1.05 + 0.003 * rng.standard_normal(len(pump_m))).reindex(months).fillna(0)
    gas_sa = gas_nsa - np.array([seas[m.month] for m in months])

    hh_m = np.log(hh.resample("MS").mean()).diff().reindex(months).fillna(0)
    es = np.zeros(len(months))
    core = np.zeros(len(months))
    food = np.zeros(len(months))
    shelter = np.zeros(len(months))
    for t in range(3, len(months)):
        es[t] = 0.001 + 0.2 * es[t - 1] + 0.12 * hh_m.iloc[t - 1] + 0.008 * rng.standard_normal()
        food[t] = 0.0008 + 0.5 * food[t - 1] + 0.0015 * rng.standard_normal()
        shelter[t] = 0.0008 + 0.6 * shelter[t - 1] + 0.2 * shelter[t - 2] + 0.0006 * rng.standard_normal()
        core[t] = 0.0006 + 0.3 * core[t - 1] + 0.2 * core[t - 2] + 0.35 * shelter[t] + 0.0012 * rng.standard_normal()
    energy = 0.5 * gas_sa.to_numpy() + 0.5 * es + 0.001 * rng.standard_normal(len(months))
    median = core + 0.0007 * rng.standard_normal(len(months))
    cpi = 0.8 * core + 0.135 * food + 0.065 * energy + 0.0002 * rng.standard_normal(len(months))
    spx_m = np.log(spx.resample("MS").mean()).diff().reindex(months).fillna(0).to_numpy()
    pce_core = 0.0001 + 0.75 * core + 0.04 * spx_m + 0.0008 * rng.standard_normal(len(months))
    pce = 0.88 * pce_core + 0.08 * food + 0.04 * energy + 0.0003 * rng.standard_normal(len(months))

    def idx(x, lag_months):
        s = pd.Series(100 * np.exp(np.cumsum(x)), index=months)
        if truth:
            return s
        return s[s.index <= asof.to_period("M").to_timestamp() - pd.DateOffset(months=lag_months)]

    # As of mid-December: November CPI is out, October PCE is the latest.
    m = {"cpi": idx(cpi, 1), "cpi_core": idx(core, 1), "cpi_food": idx(food, 1),
         "cpi_energy": idx(energy, 1), "cpi_gas_sa": idx(gas_sa.to_numpy(), 1),
         "cpi_gas_nsa": idx(gas_nsa.to_numpy(), 1), "cpi_energy_services": idx(es, 1),
         "cpi_shelter": idx(shelter, 1), "cpi_median": idx(median, 1),
         "pce": idx(pce, 2), "pce_core": idx(pce_core, 2)}
    cut = lambda x: x[x.index <= asof]  # noqa: E731
    series = {**m, "retail_gas": cut(retail), "rbob": cut(rbob), "henry_hub": cut(hh),
              "spx": cut(spx), "wti": cut(wti)}
    return DataStore(series, {k: "demo" for k in series})

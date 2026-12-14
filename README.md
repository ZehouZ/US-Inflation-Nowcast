# US Inflation Nowcast

Daily nowcast of US **CPI** and **PCE**, headline and core, from mixed-frequency
data: daily energy and equity prices, weekly pump prices, and monthly CPI/PCE
components. Built for trading Treasuries and USD around the prints, so the
output is a full distribution of the m/m reading, including the probability of
each rounded print (0.2 vs 0.3 vs 0.4).

## Quick start

```bash
pip install -e ".[dev]"            # add ".[lseg]" on a machine with LSEG Workspace
cp .env.example .env               # put FRED_API_KEY (and optionally EIA_API_KEY) in it
python -m nowcast run              # today's nowcast
python -m nowcast --demo run       # synthetic data, no keys, to see the output format
python -m nowcast run --asof 2025-06-10   # replay a past date (masks unreleased data)
python -m nowcast backtest --start 2015-01-01 --end 2025-10-01
pytest
```

Each run prints the table and writes `outputs/nowcast_<date>.json` plus a row per
target in `outputs/history.csv`, so you can track how the nowcast drifts into
the release.

```
 measure   month    mm  mm_sd  mm_p05  mm_p95   yoy  yoy_sd
     CPI 2026-12 0.395  0.112   0.217   0.582 5.865   0.118
Core CPI 2026-12 0.587  0.125   0.385   0.793 7.253   0.134
     PCE 2026-11 0.252  0.070   0.136   0.367 6.061   0.074
Core PCE 2026-11 0.433  0.072   0.315   0.561 6.810   0.077
...
Probability of each printed (rounded) m/m
  Core CPI  2026-12  +0.3:2%  +0.4:12%  +0.5:24%  +0.6:31%  +0.7:20%  +0.8:8%  +0.9:2%
```
(The `--demo` numbers are synthetic.)

## Where it runs

Code lives here; the daily run happens on your machine, because LSEG needs
your local Workspace session. Without LSEG, every daily series falls back to
FRED (see `config/default.yaml`), so the model still runs anywhere with a FRED
key. Schedule it after the EIA Monday survey and after the energy settle, e.g.

```cron
30 18 * * 1-5  cd ~/US-Inflation-Nowcast && python -m nowcast run >> outputs/run.log 2>&1
```

## Model

Everything is in log m/m, seasonally adjusted. Unpublished months are filled
by Monte Carlo draws (5,000 by default) that flow through the block structure,
so uncertainty in, say, December gasoline reaches December headline PCE.

```
RBOB (daily) ─┐
pump (weekly) ┴─> gasoline CPI ─┐
Henry Hub (daily) -> energy services CPI ─┴─> energy CPI ─┐
food CPI (AR) ────────────────────────────────────────────┼─> headline CPI
shelter, median CPI, own lags ─> core CPI ────────────────┘
core CPI + S&P 500 (portfolio-management fees) ─> core PCE
core PCE + food CPI + energy CPI ─> headline PCE
```

| Block | Specification |
|---|---|
| Gasoline | Weekly EIA pump price interpolated daily. Past the last survey, pump = last survey + k·ΔEWMA(RBOB, half-life 7d), k estimated on weekly data. Days after the last RBOB print are a driftless random walk at 60d realized vol, so the band collapses as the month fills in. CPI gasoline NSA is bridged on Δlog monthly-average pump price; SA subtracts the average NSA–SA gap for that calendar month over 5 years. |
| Energy services | Own lag + lagged Henry Hub monthly average. |
| Energy | Gasoline SA + energy services, 72m rolling window so weights track relative importance. |
| Food, shelter | AR(2). |
| Core CPI | Ridge bridge on own lags 1–3, lagged Cleveland Fed median CPI, contemporaneous shelter, January dummy; pandemic months excluded from the sample. |
| Headline CPI | Core + food + energy, 72m rolling window (an estimated relative-importance identity). |
| Core PCE | Core CPI + S&P 500 monthly-average returns (t, t−1) for portfolio-management fees + January dummy. |
| Headline PCE | Core PCE + food CPI + energy CPI. |

Residual uncertainty is bootstrapped from each block's in-sample residuals, so
fat tails come through. Parameter uncertainty is not included yet.

**Judgement overrides.** Pin any block for a month in the config, e.g.
`overrides: {core_cpi: {"2026-12": {mean: 0.28}}}`. The downstream blocks
(headline CPI, both PCEs) re-compute from it.

**Y/Y** is chained from the SA index. Published y/y is NSA; the gap is usually
under a basis point or two but can matter around seasonal-factor revisions.

## Data

| Series | Primary | Fallback |
|---|---|---|
| CPI and components, PCE | FRED | – |
| Median CPI | FRED (Cleveland Fed) | – |
| Retail gasoline (weekly) | EIA API v2 | FRED `GASREGW` |
| RBOB | LSEG `RBc1` | FRED `DGASNYH` (NYH spot) |
| Henry Hub | LSEG `NGc1` | FRED `DHHNGSP` |
| WTI | LSEG `CLc1` | FRED `DCOILWTICO` |
| S&P 500 | LSEG `.SPX` | FRED `SP500` |

Series are cached in `.cache/` for 6 hours; `--refresh` forces a pull.
Keep a series on one source across history, since the bridges are estimated
on whatever source is used.

## Known limits and next steps

- **Backtest uses latest-vintage data**, so revisions and seasonal-factor
  updates leak a little. `data/fred.py` already takes a `realtime` date for
  ALFRED vintages; wiring that into `backtest` is the next step for honest
  real-time errors.
- **Core is thin on high-frequency information.** Natural additions: Manheim
  used-vehicle index (lagged 2m into used cars), airfares from jet fuel,
  PPI components that feed PCE (airfares, health care, portfolio management)
  on CPI day, and a residual-seasonality term beyond January.
- **Market comparison.** Add CPI fixing swaps / breakevens from LSEG and report
  model minus market per print.
- **Mixed-frequency state space.** The bridges handle the ragged edge
  directly; a dynamic factor model (Kalman filter on a daily/monthly state)
  is the natural extension once more daily series are in.

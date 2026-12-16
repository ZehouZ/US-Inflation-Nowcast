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
python -m nowcast run              # today's nowcast (DFM; first run estimates ~1.5 min)
python -m nowcast --model bridge run   # bridge-equation benchmark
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

## LSEG on your machine

With Workspace open, LSEG takes over the daily energy prices (fresher than FRED)
and adds food and metals futures, FX, freight and, once their codes are pinned
down, Manheim, ISM prices, NFIB price plans and Zillow rents (see the
"LSEG only" section of `config/default.yaml`).

```bash
pip install -e ".[lseg,dev]"
python scripts/check_lseg.py          # which codes work with your entitlements -> outputs/lseg_check.md
python scripts/compare_blocks.py "ppi,markets" "ppi,markets,lseg_food" \
    "ppi,markets,lseg_goods" "ppi,markets,lseg_used_cars" "ppi,markets,lseg_surveys" \
    "ppi,markets,lseg_shelter"         # real-data backtest per block -> outputs/compare_blocks.csv
```

`check_lseg.py` also searches LSEG for series without a verified code and for
the market-layer items (CPI swaps, fixings, Reuters consensus). Its report
holds codes and dates only. A block goes into `dfm.use_blocks` only if it
lowers backtest RMSE. Cached DFM parameters are re-estimated automatically
when a series switches source (e.g. FRED spot to LSEG futures).

## Market layer

After the nowcast, `run` compares the model's print distribution with the
street: P(rounded print above / at / below consensus) for each month that has
a consensus, plus the latest 1y and 2y zero-coupon CPI swaps from LSEG.
Consensus is typed under `consensus:` in the config, or read from the Reuters
poll RICs once `market_layer.poll_field` is set. Every LSEG poll snapshot is
appended to `outputs/market_snapshots.csv`, which builds the poll history that
LSEG does not provide, for a later model-vs-consensus backtest.

## Which model runs

`model: hybrid` (default) takes CPI and core CPI from the bridge model with a
bottom-up core (used cars, airfares, shelter, new vehicles, apparel, medical
services, rest of core) and PCE and core PCE from the DFM. That split is what
the real-time backtest picked (ALFRED vintages, nowcast the day before each
first release, scored on the first print, 2018 to Oct 2026 excluding 2020-22):
the bridge wins CPI (RMSE 0.084 vs 0.096, DM t -3.2) and core CPI (0.079 vs
0.086), the DFM wins PCE on the day before its release (core PCE 0.075 vs
0.079). `python -m nowcast backtest --vintage` reruns that test; results are in
`results/`. Changes are accepted only if they lower that real-time error.

## Model

Default is a **mixed-frequency dynamic factor model** estimated by EM with a
Kalman filter and Durbin-Koopman smoother, run on a business-day grid
(`nowcast/models/dfm.py`). The earlier bridge-equation system is kept as a
benchmark (`--model bridge`).

### State (percent units: 100 x log prices, 100 x log m/m)

| Block | States | Dynamics |
|---|---|---|
| Gasoline | `g` log RBOB; `s` EWMA of `g` (pump lag, half-life 5 bdays); `m` retail margin | `g`, `m` random walks; `s_t = a g_t + (1-a) s_{t-1}` |
| Natural gas | `h` log Henry Hub | random walk |
| Equities | `z` log S&P 500 | random walk |
| Month-average cumulators | `A, P` for `s`; `Am, Pm` for `m`; `B, B1, B2` for `h`; `C, C1` for `z` | running mean over the month's business days, rolled at month start |
| Common inflation factor | `f`, `f1` | AR(2), moves on the first business day of each month; shock variance fixed at 1 |
| Idiosyncratic | `core`, `shelter`, `food`, `es` (energy services), `pce` | AR(1), monthly |

### Measurement

| Series | Frequency | Loads on |
|---|---|---|
| RBOB, Henry Hub, S&P 500 | daily | `g`, `h`, `z` (unit loading) |
| EIA pump price | weekly | `c + b·s + m` |
| CPI gasoline (SA) | monthly | `dG = A−P`, `dM = Am−Pm`, seasonal covariate |
| CPI energy services | monthly | last month's Henry Hub change `B1−B2` + `es` |
| CPI food, shelter | monthly | `f, f1` + own idiosyncratic |
| Core CPI | monthly | `f, f1, shelter` + `core`, January dummy |
| Median CPI | monthly | `f, f1, shelter` |
| Core PCE | monthly | `f, f1, core, shelter`, S&P month-average change `C−C1` + `pce`, January dummy |

Monthly flows of daily prices are exact business-day averages through the
cumulators, so a partial month is simply a cumulator with fewer observed
days. The ragged edge (unpublished months, holidays, S&P history on FRED
starting in 2016) is missing data to the filter.

**Aggregates.** Energy CPI, headline CPI and headline PCE are near-exact
weighted sums of components. Putting them in the filter with tiny noise
forced every component's measurement error into the latent states (it bent
the retail-margin path), so they are built from the joint component draws by
an estimated aggregation identity on a 72-month rolling window.

**Uncertainty.** The joint smoothed distribution of the state on every
target month-end (cross-time covariances from the Durbin-Koopman recursions)
is sampled 5,000 times and pushed through the measurement equations, so
core CPI, core PCE and headline draws are correlated as the model implies.
Print probabilities are the share of draws rounding to each 0.1. These are
Gaussian; parameter uncertainty is not included.

**Judgement overrides.** `overrides: {core_cpi: {"2026-12": {mean: 0.28, sd: 0.03}}}`
enters as an extra observation, so the filter moves the shared states and
core PCE and headline update consistently. Overrides never enter EM.

**Estimation.** Cold start runs up to 100 EM iterations (~1.5 min on ~20
years of business days). Parameters are cached in `.cache/dfm_params.pkl`
and daily runs warm-start with 5 iterations; `--reestimate` forces a full
fit, and a fit older than 30 days is redone automatically. Pandemic months
(2020-03 to 2021-12) are dropped from the monthly likelihood.

**Synthetic backtest** (46 months, `--demo`, nowcast on the day before CPI):

| | RMSE DFM | RMSE bridge | RMSE naive | 90% band coverage DFM |
|---|---|---|---|---|
| CPI | 0.100 | 0.098 | 0.238 | 0.98 |
| Core CPI | 0.110 | 0.111 | 0.131 | 0.98 |
| PCE | 0.113 | 0.114 | 0.260 | 0.89 |
| Core PCE | 0.115 | 0.118 | 0.230 | 0.91 |

The synthetic data is generated by a bridge-like process, so a tie is the
expected result there; the comparison that matters is on your real data:
`python -m nowcast backtest --model dfm` vs `--model bridge`.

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
- **More daily and weekly series in the DFM**: breakevens and CPI fixings
  loading on `f`, jet fuel for airfares, Manheim for used cars.
- **Student-t or mixture shocks** for fatter tails in the print probabilities.

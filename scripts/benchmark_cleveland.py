"""Our backtest vs the Cleveland Fed's real-time nowcast on the same days.

    python scripts/benchmark_cleveland.py outputs/backtest_dfm_cpi_blocks_ppi+markets.csv [--at cpi]

For each month in the backtest file, takes the Cleveland Fed nowcast
published on or before our nowcast date (the day before the CPI or PCE
release) and compares errors against the same actuals. Excludes 2020-22.
Cleveland's numbers are as published in real time; ours use latest-vintage
data, which flatters ours a little."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nowcast.config import load_config  # noqa: E402
from nowcast.data import clevelandfed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--at", choices=["cpi", "pce"], default=None, help="default: read from the file name")
    a = ap.parse_args()
    cfg = load_config()
    lag = cfg["release_lag_days"]
    cle = clevelandfed.load(cfg.get("cache_dir", ".cache"))
    rows = []
    for f in a.files:
        at = a.at or ("pce" if "_pce" in Path(f).name else "cpi")
        d = pd.read_csv(f, parse_dates=["month"])
        d = d[(d.month < "2020-01-01") | (d.month >= "2023-01-01")]
        if "asof" in d:  # the backtest's own nowcast dates (real-time runs use actual release dates)
            d["asof"] = pd.to_datetime(d["asof"])
        else:
            d["asof"] = d.month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=int(lag[at]) - 1)
        cv = []
        for r in d.itertuples():
            c = cle[(cle.target == r.month) & (cle.measure == r.measure) & (cle.date <= r.asof)]
            cv.append(c.sort_values("date").value.iloc[-1] if len(c) else np.nan)
        d["cleveland"] = cv
        d = d.dropna(subset=["cleveland"])
        targets = ["actual"] + (["actual_first"] if "actual_first" in d and d.actual_first.notna().any() else [])
        for (meas, g), tgt in [(mg, t) for mg in d.groupby("measure") for t in targets]:
            g = g.dropna(subset=[tgt])
            e_m, e_c = g.nowcast - g[tgt], g.cleveland - g[tgt]
            dd = e_m ** 2 - e_c ** 2
            c = dd - dd.mean()
            t = dd.mean() / np.sqrt((c.var() + 2 * (c * c.shift()).sum() / len(dd)) / len(dd))
            rows.append({"file": Path(f).name, "at": at, "measure": meas, "scored_vs": tgt, "n": len(g),
                         "rmse_model": np.sqrt((e_m ** 2).mean()), "rmse_cleveland": np.sqrt((e_c ** 2).mean()),
                         "dm_t_model_vs_cleveland": t,
                         "hit_rounded_model": (np.round(g.nowcast, 1) == np.round(g[tgt], 1)).mean(),
                         "hit_rounded_cleveland": (np.round(g.cleveland, 1) == np.round(g[tgt], 1)).mean()})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    out = Path(cfg.get("output_dir", "outputs"))
    t.to_csv(out / "benchmark_cleveland.csv", index=False)
    print(f"\nWrote {out / 'benchmark_cleveland.csv'}  (negative DM t = model better)")


if __name__ == "__main__":
    main()

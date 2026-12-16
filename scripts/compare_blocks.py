"""Backtest the DFM with different indicator blocks and compare.

    python scripts/compare_blocks.py "ppi,markets" "ppi,markets,lseg_food" "ppi,markets,lseg_used_cars"

The first set is the baseline. Each set is backtested the day before the CPI
release (all measures) and the day before the PCE release (PCE only), several
runs in parallel. Prints RMSE (excluding 2020-22), 90% band coverage and a
Diebold-Mariano t-stat against the baseline (negative = better)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nowcast.config import load_config  # noqa: E402


def run(cfg_path, tag, at, start, end):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "nowcast", "--config", cfg_path, "--model", "dfm", "backtest",
           "--start", start, "--end", end, "--at", at, "--tag", tag]
    subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return tag, at


def load(out, tag, at):
    f = out / f"backtest_dfm_{at}_{tag}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, parse_dates=["month"])
    return d[(d.month < "2020-01-01") | (d.month >= "2023-01-01")]


def dm(a, b):
    j = a.merge(b, on=["month", "measure"], suffixes=("_a", "_b"))
    d = (j.nowcast_a - j.actual_a) ** 2 - (j.nowcast_b - j.actual_b) ** 2
    n = len(d)
    if n < 10:
        return np.nan
    c = d - d.mean()
    lr = c.var() + 2 * (c * c.shift()).sum() / n  # HAC, one lag
    return d.mean() / np.sqrt(lr / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="comma-separated block lists; first is the baseline")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-10-01")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    base = load_config()
    out = ROOT / base.get("output_dir", "outputs")
    tmp = Path(tempfile.mkdtemp())
    jobs = []
    for s in a.sets:
        tag = "blocks_" + (s.replace(",", "+") or "none")
        cfg = dict(base)
        cfg["dfm"] = {**base["dfm"], "use_blocks": [b for b in s.split(",") if b]}
        p = tmp / f"{tag}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        jobs += [(str(p), tag, at) for at in ("cpi", "pce")]
    with ThreadPoolExecutor(a.jobs) as ex:
        for tag, at in ex.map(lambda j: run(*j, a.start, a.end), jobs):
            print("done", tag, at, flush=True)

    rows = []
    base_tag = "blocks_" + (a.sets[0].replace(",", "+") or "none")
    for _, tag, at in jobs:
        d, b = load(out, tag, at), load(out, base_tag, at)
        if d is None:
            rows.append({"blocks": tag[7:], "at": at, "measure": "(failed)"})
            continue
        for meas, g in d.groupby("measure"):
            gb = b[b.measure == meas] if b is not None else None
            rows.append({"blocks": tag[7:], "at": at, "measure": meas, "n": len(g),
                         "rmse": np.sqrt(((g.nowcast - g.actual) ** 2).mean()),
                         "cover90": ((g.pit > .05) & (g.pit < .95)).mean(),
                         "dm_vs_base": dm(g, gb) if gb is not None and tag != base_tag else np.nan})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    t.to_csv(out / "compare_blocks.csv", index=False)
    print(f"\nWrote {out / 'compare_blocks.csv'}")


if __name__ == "__main__":
    main()

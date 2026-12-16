"""Command line: `python -m nowcast run`, `python -m nowcast backtest`."""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine
from .config import load_config, load_env


def _store(args, cfg):
    if args.demo:
        from .demo import make_store
        return make_store(asof=args.asof or "2026-12-14")
    from .data.store import load_all
    return load_all(cfg, use_cache=not args.refresh)


def _params_cache(cfg) -> Path:
    return Path(cfg.get("cache_dir", ".cache")) / "dfm_params.pkl"


def _nowcast(store, cfg, asof, args):
    model = args.model or cfg.get("model", "dfm")
    if model == "bridge":
        return engine.run(store, cfg, asof, horizon=args.horizon)
    if model == "hybrid":
        # each release from the model that wins it in the real-time backtest:
        # CPI side from the bottom-up bridge, PCE side from the DFM
        b = engine.run(store, cfg, asof, horizon=args.horizon)
        d = _nowcast(store, cfg, asof, argparse.Namespace(**{**vars(args), "model": "dfm"}))
        cpi_side = set(cfg.get("hybrid", {}).get("from_bridge", ["cpi", "cpi_core"]))
        draws = {k: (b.draws if k in cpi_side else d.draws).get(k, {}) for k in set(b.draws) | set(d.draws)}
        draws = {k: v for k, v in draws.items() if v}
        return engine.NowcastResult(asof, draws, {**d.levels, **b.levels},
                                    {"hybrid": {"from_bridge": sorted(cpi_side)}, "bridge": b.models,
                                     "dfm": d.models}, {**d.sources, **b.sources})
    cache = _params_cache(cfg)
    params = None
    max_age = cfg.get("dfm", {}).get("params_max_age_days", 30) * 86400
    if cache.exists() and not args.reestimate and time.time() - cache.stat().st_mtime < max_age:
        saved = pd.read_pickle(cache)
        # re-estimate if any series now comes from a different source (e.g. LSEG
        # RBOB futures instead of FRED NY Harbor spot): loadings would not carry over
        if isinstance(saved, dict) and saved.get("sources") == store.sources:
            params = saved["params"]
    res, params = engine.run_dfm(store, cfg, asof, horizon=args.horizon, params=params)
    if not args.asof:  # only live runs refresh the cached parameters
        cache.parent.mkdir(exist_ok=True)
        pd.to_pickle({"params": params, "sources": dict(store.sources)}, cache)
    return res


def cmd_run(args) -> None:
    cfg = load_config(args.config)
    store = _store(args, cfg)
    asof = pd.Timestamp(args.asof or pd.Timestamp.today().normalize())
    if args.asof:  # replaying a past date: hide what was not yet published
        store = store.asof(asof, cfg.get("release_lag_days"))
    if cfg.get("fit_first_release") and not args.demo and not args.asof:
        from .data.store import attach_first_release
        store = attach_first_release(store, cfg, max_age_hours=0 if args.refresh else 20)
    res = _nowcast(store, cfg, asof, args)

    pd.set_option("display.width", 160)
    cols = ["measure", "month", "mm", "mm_sd", "mm_p05", "mm_p95", "yoy", "yoy_sd"]
    print(f"\nUS inflation nowcast as of {asof:%Y-%m-%d}  (m/m % SA, y/y % from SA index)\n")
    tbl = res.table()
    print(tbl[cols].round(3).to_string(index=False))
    if args.verbose:
        print("\nComponents")
        print(res.table(engine.DIAGNOSTIC)[cols].round(3).to_string(index=False))
    print("\nProbability of each printed (rounded) m/m")
    probs = {}
    for var, label in engine.HEADLINE.items():
        for m in sorted(res.draws.get(var, {})):
            p = res.print_probs(var, m)
            probs[f"{var}:{m:%Y-%m}"] = p
            print(f"  {label:9s} {m:%Y-%m}  " + "  ".join(f"{k}:{v:.0%}" for k, v in p.items()))

    out = Path(cfg.get("output_dir", "outputs"))
    out.mkdir(exist_ok=True)
    from . import market
    live_lseg = not args.asof and any(str(v).startswith("lseg") for v in store.sources.values())
    mkt = market.report(res, cfg, out, use_lseg=live_lseg, use_web=not (args.demo or args.asof))
    payload = {"asof": str(asof.date()), "nowcast": tbl.round(4).to_dict("records"),
               "components": res.table(engine.DIAGNOSTIC).round(4).to_dict("records"),
               "print_probabilities": probs, "market": mkt, "models": res.models, "sources": res.sources}
    (out / f"nowcast_{asof:%Y-%m-%d}.json").write_text(json.dumps(payload, indent=2, default=str))
    hist = out / "history.csv"
    tbl.insert(0, "asof", str(asof.date()))
    if hist.exists():
        old = pd.read_csv(hist)
        tbl = pd.concat([old[old["asof"] != str(asof.date())], tbl])
    tbl.round(4).to_csv(hist, index=False)
    print(f"\nSaved {out / f'nowcast_{asof:%Y-%m-%d}.json'} and appended {hist}")


def cmd_backtest(args) -> None:
    """Pseudo-real-time: for each month, nowcast it on the day before its CPI
    release using only data that was out by then (latest vintage, so CPI
    revisions and seasonal-factor updates leak a little). Compares to a naive
    'same as last month' forecast."""
    cfg = load_config(args.config)
    cfg["simulation"]["draws"] = 1000
    model = args.model or cfg.get("model", "dfm")
    full = _store(args, cfg)
    lag = cfg["release_lag_days"]
    rows, params = [], None
    vint = None
    if getattr(args, "vintage", False):
        from .data.store import Vintages
        vint = Vintages(full, cfg)
        first = {v: vint.first_release_mm(v) for v in engine.HEADLINE}
    at = getattr(args, "at", "cpi") or "cpi"
    measures = engine.HEADLINE if at == "cpi" else [v for v in engine.HEADLINE if v.startswith("pce")]
    for m in pd.date_range(args.start, args.end, freq="MS"):
        # the day before the CPI (or PCE) release for month m
        asof = m + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag[at] - 1)
        if vint:  # real time: the day before the actual first release
            rd = vint.release_date(at, m)
            if rd is None or pd.isna(rd):
                continue
            asof = rd - pd.Timedelta(days=1)
        view = vint.asof(full, asof, lag) if vint else full.asof(asof, lag)
        try:
            if model == "bridge":
                res = engine.run(view, cfg, asof, horizon=-1)
            else:  # warm-start EM month to month
                res, params = engine.run_dfm(view, cfg, asof, horizon=-1, params=params)
        except Exception as e:  # keep going; report the gap
            logging.warning("%s: %s", m.date(), e)
            continue
        for var in measures:
            # skip months with no clean one-month change (e.g. Oct/Nov 2025)
            d = engine.monthly_log_change(full[var], var, cfg)
            pm = m - pd.DateOffset(months=1)
            if m not in res.draws.get(var, {}) or m not in d.index or pm not in d.index:
                continue
            x = 100 * np.expm1(res.draws[var][m])
            actual = 100 * np.expm1(d[m])
            prev = 100 * np.expm1(d[pm])
            fr = first[var].get(m, np.nan) if vint else np.nan
            rows.append({"month": m, "asof": asof, "measure": var, "actual": actual, "nowcast": x.mean(),
                         "sd": x.std(), "p05": np.quantile(x, .05), "p95": np.quantile(x, .95),
                         "actual_first": 100 * np.expm1(fr) if np.isfinite(fr) else np.nan,
                         "naive": prev, "pit": (x < actual).mean(),
                         "p_print": (np.round(x, 1) == round(actual, 1)).mean()})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no backtest rows")
        return
    df["err"], df["err_naive"] = df.nowcast - df.actual, df.naive - df.actual
    if vint:
        e1 = (df.nowcast - df.actual_first) ** 2
        print("RMSE vs first release:", np.sqrt(e1.groupby(df.measure).mean()).round(3).to_dict())
    summ = df.groupby("measure").agg(
        n=("err", "size"),
        rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
        rmse_naive=("err_naive", lambda e: np.sqrt((e ** 2).mean())),
        # share of months where the realized print fell in the central 90% band
        cover90=("pit", lambda u: ((u > 0.05) & (u < 0.95)).mean()),
        # average probability the model put on the print that came out
        p_actual_print=("p_print", "mean"))
    print(summ.round(3).to_string())
    out = Path(cfg.get("output_dir", "outputs"))
    out.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if getattr(args, "tag", None) else ""
    tag += "_vintage" if vint else ""
    df.to_csv(out / f"backtest_{model}_{at}{tag}.csv", index=False)


def main(argv=None) -> None:
    load_env()
    p = argparse.ArgumentParser(prog="nowcast", description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--demo", action="store_true", help="synthetic data, no keys needed")
    p.add_argument("--refresh", action="store_true", help="ignore the local cache")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--model", choices=["hybrid", "dfm", "bridge"], default=None, help="override config")
    p.add_argument("--reestimate", action="store_true", help="DFM: full EM instead of warm start")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="today's nowcast")
    r.add_argument("--asof", default=None, help="replay a past date (YYYY-MM-DD)")
    r.add_argument("--horizon", type=int, default=0, help="extra months beyond the as-of month")
    r.set_defaults(func=cmd_run)
    b = sub.add_parser("backtest", help="pseudo-real-time backtest")
    b.add_argument("--start", default="2015-01-01")
    b.add_argument("--end", default="2025-10-01")
    b.add_argument("--asof", default=None)
    b.add_argument("--at", choices=["cpi", "pce"], default="cpi",
                   help="nowcast the day before the CPI release (all measures) or the PCE release (PCE only)")
    b.add_argument("--tag", default=None, help="suffix for the output file")
    b.add_argument("--vintage", action="store_true",
                   help="real time: monthly FRED inputs as published on each nowcast date (ALFRED); "
                        "also scores against the first-release print")
    b.set_defaults(func=cmd_backtest)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()

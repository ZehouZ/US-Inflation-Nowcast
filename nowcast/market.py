"""Market layer: the model's print distribution against the street.

Kept outside the model on purpose (see the literature review): consensus and
CPI swaps are what the market already prices, so the useful output is where
the model disagrees with them, not a blend.

Consensus comes from, in order:
  1. `consensus:` in the config, typed in by hand (any source, e.g. Bloomberg);
  2. a Reuters poll snapshot from LSEG (`market_layer` RICs), once the field
     holding the poll median is known (`market_layer.poll_field`).
Every LSEG snapshot is appended to outputs/market_snapshots.csv, so a history
of the poll builds up for a later backtest (LSEG history returns only the
actual prints for these RICs, not past polls).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

POLL_RICS = {"cpi": "USCPI=ECI", "cpi_core": "USCPF=ECI"}
SNAP_FIELDS = ["CF_LAST", "ECON_ACT", "ECON_PRIOR", "FCAST_PRD", "GEN_VAL1", "GEN_VAL2", "GEN_VAL3",
               "GEN_VAL4", "GEN_VAL5", "DSPLY_NAME"]
SWAP_RICS = {"1y": "USCPIZ1Y=", "2y": "USCPIZ2Y="}


def _period(s) -> pd.Timestamp | None:
    try:
        return pd.Timestamp(pd.to_datetime(str(s), format="%b %Y"))
    except Exception:
        return None


def lseg_snapshot(out_dir: Path) -> pd.DataFrame:
    """Poll RIC fields now; appended to market_snapshots.csv."""
    from .data import lseg
    ld = lseg._ld()
    df = ld.get_data(universe=list(POLL_RICS.values()), fields=SNAP_FIELDS)
    df.insert(0, "taken_utc", pd.Timestamp.now(tz="UTC").floor("s").tz_localize(None))
    p = out_dir / "market_snapshots.csv"
    df.to_csv(p, mode="a", header=not p.exists(), index=False)
    return df


def swap_levels(days: int = 10) -> pd.DataFrame:
    """Recent 1y/2y zero-coupon CPI swap mids (daily history needs short windows)."""
    from .data import lseg
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    cols = {}
    for k, ric in SWAP_RICS.items():
        cols[k] = lseg.fetch(ric, field="MID_PRICE", start=f"{end - pd.Timedelta(days=days * 2):%Y-%m-%d}",
                             years_per_call=1).tail(days)
    return pd.DataFrame(cols)


def consensus(cfg: dict, snap: pd.DataFrame | None) -> dict[tuple[str, pd.Timestamp], float]:
    """{(var, month): consensus m/m %}. Manual entries win over LSEG."""
    out = {}
    field = (cfg.get("market_layer") or {}).get("poll_field")
    if snap is not None and field and field in snap.columns:
        ric_var = {v: k for k, v in POLL_RICS.items()}
        for _, r in snap.iterrows():
            var, m = ric_var.get(r.get("Instrument")), _period(r.get("FCAST_PRD"))
            # before the release the period is the upcoming month and ECON_ACT is empty
            if var and m is not None and pd.isna(r.get("ECON_ACT")) and pd.notna(r.get(field)):
                out[(var, m)] = float(r[field])
    alias = {"core_cpi": "cpi_core", "core_pce": "pce_core"}
    for var, months in (cfg.get("consensus") or {}).items():
        for m, v in (months or {}).items():
            out[(alias.get(var, var), pd.Timestamp(f"{m}-01"))] = float(v)
    return out


def compare(res, cons: dict[tuple[str, pd.Timestamp], float]) -> pd.DataFrame:
    """Model vs consensus for every nowcast month that has a consensus."""
    rows = []
    for (var, m), c in sorted(cons.items()):
        d = res.draws.get(var, {}).get(m)
        if d is None:
            continue
        x = 100 * np.expm1(d)
        pr = np.round(x, 1)
        rows.append({"measure": var, "month": f"{m:%Y-%m}", "consensus": c,
                     "model_mean": float(x.mean()), "gap": float(x.mean() - c),
                     "p_above": float((pr > round(c, 1) + 1e-9).mean()),
                     "p_equal": float((np.abs(pr - round(c, 1)) < 1e-9).mean()),
                     "p_below": float((pr < round(c, 1) - 1e-9).mean())})
    return pd.DataFrame(rows)


def cleveland_compare(res, cle: pd.DataFrame) -> pd.DataFrame:
    """Model vs the Cleveland Fed's latest nowcast for every nowcast month."""
    rows = []
    for var, months in res.draws.items():
        for m, d in months.items():
            if (m, var) in cle.index:
                x = 100 * np.expm1(d)
                c = float(cle.loc[(m, var), "value"])
                rows.append({"measure": var, "month": f"{m:%Y-%m}", "cleveland": c,
                             "cleveland_date": f"{cle.loc[(m, var), 'date']:%Y-%m-%d}",
                             "model_mean": float(x.mean()), "gap": float(x.mean() - c),
                             "p_print_above_cleveland_rounded": float((np.round(x, 1) > round(c, 1) + 1e-9).mean())})
    return pd.DataFrame(rows)


def report(res, cfg: dict, out_dir: Path, use_lseg: bool = True, use_web: bool = True) -> dict:
    """Print the market layer; returns it for the JSON output."""
    snap = swaps = None
    cle = None
    try:
        if not use_web:
            raise RuntimeError("demo or replay run")
        from .data import clevelandfed
        cle = cleveland_compare(res, clevelandfed.asof(
            clevelandfed.load(cfg.get("cache_dir", ".cache")), pd.Timestamp.today()))
    except Exception as e:
        log.info("no Cleveland Fed nowcast: %s", e)
    if cle is not None and len(cle):
        from .engine import HEADLINE
        print("\nModel vs Cleveland Fed nowcast (m/m %)")
        for r in cle.itertuples():
            if r.measure in HEADLINE:
                print(f"  {HEADLINE[r.measure]:9s} {r.month}  Cleveland {r.cleveland:+.2f} ({r.cleveland_date})  "
                      f"model {r.model_mean:+.2f}  gap {r.gap * 100:+.0f}bp")
    if use_lseg:
        try:
            snap = lseg_snapshot(out_dir)
        except Exception as e:
            log.info("no LSEG poll snapshot: %s", e)
        try:
            swaps = swap_levels()
        except Exception as e:
            log.info("no LSEG swap levels: %s", e)
    cmp = compare(res, consensus(cfg, snap))
    print("\nModel vs consensus (probability the rounded print is above / at / below)")
    if cmp.empty:
        print("  no consensus for the nowcast months: add it under `consensus:` in the config"
              + ("" if snap is None else " (LSEG poll snapshot saved to market_snapshots.csv)"))
    else:
        for r in cmp.itertuples():
            print(f"  {r.measure:9s} {r.month}  cons {r.consensus:+.1f}  model {r.model_mean:+.2f}  "
                  f"above {r.p_above:.0%}  at {r.p_equal:.0%}  below {r.p_below:.0%}")
    if swaps is not None and len(swaps):
        last, first = swaps.iloc[-1], swaps.iloc[0]
        print("\nCPI zero-coupon swaps (mid, %): " + "  ".join(
            f"{k} {last[k]:.2f} ({(last[k] - first[k]) * 100:+.0f}bp over {len(swaps)}d)" for k in swaps.columns))
    return {"consensus_comparison": cmp.round(4).to_dict("records"),
            "cleveland_fed": [] if cle is None else cle.round(4).to_dict("records"),
            "swaps": None if swaps is None else swaps.round(4).reset_index().astype(str).to_dict("records")}

"""Show what LSEG returns for the market-layer codes (consensus polls, CPI
swaps, fixings), so the comparison layer can be written against real fields.

    python scripts/probe_market_layer.py
Writes outputs/market_probe.md: for each code, the columns and last rows of
its history and of a snapshot. Codes and numbers only, no credentials."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from nowcast.config import load_config  # noqa: E402
from nowcast.data import lseg  # noqa: E402

EXTRA = ["aUSCPIAR", "aUSCPFAR", "aUSPCEMAR"]  # actuals, to line polls up with prints


def show(df: pd.DataFrame | None, rows: int = 8) -> str:
    if df is None or df.empty:
        return "(empty)"
    return "```\n" + df.tail(rows).to_string() + "\n```"


def main() -> None:
    cfg = load_config()
    ld = lseg._ld()
    codes = []
    for name, spec in (cfg.get("market_layer") or {}).items():
        c = spec.get("lseg")
        codes += [(name, x) for x in (c if isinstance(c, list) else [c] if c else [])]
    codes += [("actual", x) for x in EXTRA]
    out = ["# Market-layer probe", ""]
    for name, ric in codes:
        out += [f"## {name}: {ric}", ""]
        for label, call in (
            ("history, monthly, 2023 on", lambda: ld.get_history(universe=ric, interval="monthly",
                                                                 start="2023-01-01", end="2027-01-01")),
            ("history, daily, last 3 months", lambda: ld.get_history(universe=ric, interval="daily",
                                                                     start="2026-09-15", end="2027-01-01")),
            ("snapshot", lambda: ld.get_data(universe=[ric]))):
            try:
                df = call()
                out += [f"**{label}** columns: {list(df.columns) if df is not None else None}", show(df), ""]
            except Exception as e:
                out += [f"**{label}** failed: {str(e)[:200]}", ""]
    lseg.close()
    p = Path(cfg.get("output_dir", "outputs"))
    p.mkdir(exist_ok=True)
    (p / "market_probe.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()

"""Check which LSEG codes in the config work with your entitlements.

Run on the machine with LSEG Workspace open:
    python scripts/check_lseg.py
It fetches every series that has an LSEG source, and searches LSEG for the
series and market-layer items that have `lseg_search` (no verified code yet).
The report goes to outputs/lseg_check.md. It holds codes and dates only, no
prices beyond the latest value and no credentials, so it is safe to share."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nowcast.config import load_config  # noqa: E402
from nowcast.data import lseg  # noqa: E402


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    lines = ["# LSEG check", "", "## Codes in the config", "",
             "| series | RIC | ok | obs | first | last | latest |", "|---|---|---|---|---|---|---|"]
    searches = []
    for name, spec in cfg["series"].items():
        for src in spec.get("sources") or []:
            if "lseg" not in src:
                continue
            try:
                s = lseg.fetch(src["lseg"], field=src.get("field"), start="2000-01-01",
                               interval=src.get("interval", "daily"))
                lines.append(f"| {name} | {src['lseg']} | yes | {len(s)} | {s.index[0]:%Y-%m-%d} | "
                             f"{s.index[-1]:%Y-%m-%d} | {s.iloc[-1]:.4g} |")
            except Exception as e:
                lines.append(f"| {name} | {src['lseg']} | NO | | | | {str(e)[:60]} |")
                if spec.get("lseg_search"):
                    searches.append((name, spec["lseg_search"]))
        if not spec.get("sources") and spec.get("lseg_search"):
            searches.append((name, spec["lseg_search"]))
    for name, spec in (cfg.get("market_layer") or {}).items():
        if spec.get("lseg_search"):
            searches.append((f"market_layer.{name}", spec["lseg_search"]))

    lines += ["", "## Search results for codes still to pin down", ""]
    for name, q in searches:
        lines += [f"### {name}", f"query: `{q}`", ""]
        try:
            df = lseg.search(q, top=6)
            try:
                lines.append(df.to_markdown(index=False))
            except ImportError:  # tabulate not installed
                lines.append("```\n" + df.to_string(index=False) + "\n```")
        except Exception as e:
            lines.append(f"search failed: {e}")
        lines.append("")
    lseg.close()
    out = Path(cfg.get("output_dir", "outputs"))
    out.mkdir(exist_ok=True)
    (out / "lseg_check.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote {out / 'lseg_check.md'}")


if __name__ == "__main__":
    main()

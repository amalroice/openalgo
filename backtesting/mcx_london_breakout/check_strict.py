"""Re-run chosen setups with original vs STRICT retest fills and compare train/test stats.

Run:  uv run python backtesting/mcx_london_breakout/check_strict.py CRUDEOIL
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import engine2 as E2  # noqa: E402
from search2 import TEST, TRAIN, cap_mask, wstats  # noqa: E402

CASES = [  # (group key, filters, cap, exit column)
    ((15, "1530", "LONC", "SW", "RT"), ("f_body",), 99, "A05|0.5|2315"),
    ((15, "1530", "LONC", "SW", "RT"), (), 99, "A05|0.5|2315"),
    ((3, "1530", "LONC", "PD", "RT"), ("f_ema", "f_rsi", "f_cloc"), 99, "A10|0.5|LONC"),
]


def main() -> None:
    name = sys.argv[1]
    days, ctx = E.load_days(name)
    ctx = E2.add_trend50(ctx, days)
    alld = pd.Series(pd.to_datetime([x["day"] for x in days]))
    wk = {w: ((alld >= a) & (alld <= b)).sum() / 5 for w, (a, b) in (("tr", TRAIN), ("te", TEST))}
    cache = {}
    modes = {"orig": (False, True, False), "touch+closerule": (True, False, True),
             "through+closerule": (True, True, True), "through+stoponly": (True, True, False)}
    for strict, (st, th, cr) in modes.items():
        E2.STRICT, E2.THROUGH, E2.CLOSE_RULE = st, th, cr
        for key, filt, cap, col in CASES:
            if (key, strict) not in cache:
                cache[(key, strict)] = E2.gen_events2(days, ctx, None, *key)
            ev, out = cache[(key, strict)]
            dts = pd.to_datetime(ev["day"])
            m = np.ones(len(ev), bool)
            for f in filt:
                m &= ev[f].to_numpy(bool)
            m = cap_mask(m, pd.factorize(ev["day"])[0], cap)
            j = E.OUT_COLS.index(col)
            line = [f"{strict:18s} {key} {'+'.join(filt) or '-'} cap{cap} {col}:"]
            for w, (a, b) in (("tr", TRAIN), ("te", TEST)):
                mw = m & ((dts >= a) & (dts <= b)).to_numpy()
                win, pf, tpw = wstats(out[mw][:, [j]], wk[w])
                line.append(f"{w} win {win[0]:.0f}% PF {pf[0]:.2f} {tpw:.1f}/wk")
            sys.stdout.write("  ".join(line) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

"""NIFTY trend-day with the move threshold and stop measured in VIX-implied range instead of ATR14.

unit per day: ATR14 (live) | E = open x VIX(09:15 bar)/100/sqrt(252) | blend exp(0.77 ln E + 0.27 ln ATR - 0.1)
(the study.py regression). Same rule otherwise: first 5m close 10:45-14:00 >= k units from the open,
stop s units, exit 15:15, cost 3 pts.

Run: uv run python backtesting/vix_range/trend_vix_unit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "futures_underlying"))
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402


def run(D, unit, k, s_mult):
    e, side = C.TD.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], unit, k, 645, 840)
    o, h, lo, c = D["o"], D["h"], D["lo"], D["c"]
    rows = []
    for d in np.flatnonzero(e >= 0):
        ei, s = int(e[d]), float(side[d])
        if ei >= D["de"][d] or not unit[d] == unit[d]:
            continue
        entry = o[ei]
        sp = entry - s * s_mult * unit[d]
        xi, px = int(D["de"][d] - 1), None
        for i in range(ei, xi + 1):
            if (s > 0 and lo[i] <= sp) or (s < 0 and h[i] >= sp):
                px = (min(o[i], sp) if s > 0 else max(o[i], sp)) if i > ei else sp
                break
        if px is None:
            px = c[xi]
        rows.append((pd.Timestamp(D["dates"][d]), s * (px - entry) - 3.0))
    return pd.DataFrame(rows, columns=["date", "pts"])


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def main():
    D = C.td_dict(C.spot_bars("NIFTY"), "NIFTY")
    v = C.vix_series()
    v = v[(v > 5) & (v < 100)]
    first = v.groupby(v.index.date).first()
    vd = pd.Series(D["dates"]).map(first).to_numpy(float)
    day_open = D["o"][D["ds"]]
    E = day_open * vd / 100 / np.sqrt(252)
    atr = D["atr"]
    blend = np.exp(-0.1 + 0.77 * np.log(E) + 0.27 * np.log(atr))
    ok = np.isfinite(E) & np.isfinite(atr)
    units = {"ATR14": np.where(ok, atr, np.nan), "VIX E": np.where(ok, E, np.nan), "blend": np.where(ok, blend, np.nan)}
    print("unit    k    s    | train 2016-23: n  PF   pts  | test 2024-26: n  PF   pts | trades/wk")
    for name, u in units.items():
        for k in (0.6, 0.7, 0.8):
            for s in (0.3, 0.4, 0.5):
                t = run(D, u, k, s)
                t = t[t.date >= "2016-10-01"]
                tr, te = t[t.date < "2024-01-01"].pts, t[t.date >= "2024-01-01"].pts
                wk = len(t) / ((t.date.max() - t.date.min()).days / 7)
                mark = " <- live" if name == "ATR14" and k == 0.7 and s == 0.4 else ""
                print(f"{name:6s} {k:4} {s:4} | {len(tr):4d} {pf(tr):5.2f} {tr.sum():6.0f} | {len(te):4d} {pf(te):5.2f} {te.sum():6.0f} | {wk:.2f}{mark}")


if __name__ == "__main__":
    main()

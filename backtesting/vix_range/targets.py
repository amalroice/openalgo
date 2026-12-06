"""VIX-range profit targets on the NIFTY-linked strategies (uses out/features.pkl from apply.py).

A: target = entry +/- k x E (E = implied 1-sd day move at entry)
B: target = day low so far + k x E (long) / day high so far - k x E (short), only if beyond entry
If the trade's best price before its real exit reached the target, it books the target (minus cost);
otherwise the trade is unchanged.

Run: uv run python backtesting/vix_range/targets.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def run(t, cost, mode, k):
    new = t.pnl.copy()
    for i, r in t.iterrows():
        if not isinstance(r.ext, tuple) or len(r.ext) < 3 or r.ext[2] != r.ext[2]:
            continue
        hs, ls, best = r.ext
        if mode == "A":
            dist = k * r.E
        else:
            dist = (ls + k * r.E - r.entry) if r.dir > 0 else (r.entry - (hs - k * r.E))
            if dist <= 0:
                continue
        reached = (best - r.entry >= dist) if r.dir > 0 else (r.entry - best >= dist)
        if reached:
            new[i] = dist - cost
    return new


def main():
    allt = pd.read_pickle(OUT / "features.pkl")
    for name, (t, lot, cost) in allt.items():
        t = t.dropna(subset=["E"])
        tr = t.date < pd.Timestamp("2024-01-01")
        print(f"\n=== {name}   PF / pts x lot (Rs)   train 2016-23 | test 2024-26")
        print(f"  live rule          {pf(t.pnl[tr]):5.2f} {t.pnl[tr].sum() * lot:10.0f} | {pf(t.pnl[~tr]):5.2f} {t.pnl[~tr].sum() * lot:10.0f}")
        for mode in ("A", "B"):
            for k in (0.5, 0.75, 1.0, 1.5, 2.0):
                n = run(t, cost, mode, k)
                print(f"  {mode} k={k:<4}         {pf(n[tr]):5.2f} {n[tr].sum() * lot:10.0f} | {pf(n[~tr]):5.2f} {n[~tr].sum() * lot:10.0f}")


if __name__ == "__main__":
    main()

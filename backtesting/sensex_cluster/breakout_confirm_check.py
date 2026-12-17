"""Stress test of the two add-ons to the ADR filter found by breakout_confirm.py: relative volume, VIX up on the day.

Run: uv run python backtesting/sensex_cluster/breakout_confirm_check.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import breakout_confirm as B
import numpy as np
import pandas as pd


def main():
    bk = B.Book()
    live = B.rules(bk)["ADR 2x either way (LIVE)"][0]
    idx = bk.bars.index
    dk = np.array(idx.date)
    vol = B.panel(idx)["volume"].sum(axis=1)
    tod = np.asarray(idx.hour * 60 + idx.minute)
    rel = {n: (vol / vol.groupby(tod).transform(lambda x, n=n: x.rolling(n).mean().shift(1))).to_numpy() for n in (5, 10, 20)}
    vx = pd.Series(bk.vix, index=idx)
    vr = (vx / pd.Series(dk, index=idx).map(vx.groupby(dk).last().shift(1)).astype(float)).to_numpy()

    def run(mask):
        return bk.run(lambda x: bool(live[x[0]] and mask[x[0]]))

    def line(lab, t):
        t = t.assign(date=t.date)
        print(f"{lab:34s} {B.M.line(t)}")

    base = run(np.ones(len(idx), bool))
    line("LIVE", base)
    print("\nVOLUME of the 50 stocks vs the same time of day")
    for n in rel:
        for x in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
            line(f"{n} days, {x:g}x", run(rel[n] > x))
    print("\nVIX vs previous close")
    for x in (0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03, 1.05):
        line(f"VIX >= {100 * (x - 1):+.0f}%", run(vr > x))
    print("\nTOGETHER")
    v, w = rel[10] > 1.2, vr > 1
    line("volume and VIX", run(v & w))
    line("volume or VIX", run(v | w))
    books = {"live": base, "vol 1.2x": run(v), "VIX up": run(w), "vol or VIX": run(v | w)}
    print("\nthe live trades each one skips")
    for lab, m in (("vol 1.2x", v), ("VIX up", w), ("vol or VIX", v | w)):
        k = m[base.i.to_numpy()]
        a, b = base.rs[k], base.rs[~k]
        t = (a.mean() - b.mean()) / (a.var() / len(a) + b.var() / len(b)) ** 0.5
        print(f"{lab:12s} kept {len(a)} avg {a.mean():6.0f} | skipped {len(b)} avg {b.mean():6.0f} net {b.sum():9,.0f} | t {t:.2f}")
    print("\nby year net\n", pd.DataFrame({k: t.rs.groupby(pd.to_datetime(t.date).dt.year).sum().round() for k, t in books.items()}).to_string())
    print("\nextra 10 pts cost per trade")
    for k, t in books.items():
        line(k, t.assign(rs=t.rs - 10 * B.LOT))


if __name__ == "__main__":
    main()

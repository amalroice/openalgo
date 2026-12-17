"""Stress test of Choppiness(14) < 50 instead of the ADR filter on the SENSEX cluster (user, 2026-12-17: 2-3 trades a week).

Run: uv run python backtesting/sensex_cluster/choppiness_check.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import breakout_confirm as B
import numpy as np
import pandas as pd


def main():
    bk = B.Book()
    R = B.rules(bk)
    adr, adr15 = R["ADR 2x either way (LIVE)"][0], R["ADR 1.5x either way"][0]
    b = bk.bars
    pc = b.close.shift(1)
    tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1)

    def chop(n):
        return (100 * np.log10(tr.rolling(n).sum() / (b.high.rolling(n).max() - b.low.rolling(n).min())) / np.log10(n)).to_numpy()

    def run(mask):
        return bk.run(lambda x: bool(mask[x[0]]))

    end = pd.Timestamp(bk.days[-1][0])
    weeks = {"10y": (end - pd.Timestamp(bk.days[0][0])).days / 7, "2y": (end - pd.Timestamp(B.Y2)).days / 7}

    def line(lab, t):
        print(f"{lab:26s} /wk {len(t) / weeks['10y']:.1f} 2y {(t.date >= B.Y2).sum() / weeks['2y']:.1f} | {B.M.line(t)}")

    every = np.ones(len(b), bool)
    c14 = chop(14) < 50
    books = {"live ADR": run(adr), "no filter": run(every), "chop<50": run(c14), "chop<50 or ADR": run(c14 | adr),
             "chop<50 and ADR": run(c14 & adr), "chop<50 and ADR 1.5x": run(c14 & adr15)}
    for k, t in books.items():
        line(k, t)
    print("\nSETTINGS")
    for n in (10, 14, 20, 28):
        x = chop(n)
        for lim in (38.2, 42, 45, 48, 50, 52, 55, 58, 61.8):
            line(f"chop{n} < {lim}", run(x < lim))
    print("\nextra 10 pts cost per trade")
    for k, t in books.items():
        line(k, t.assign(rs=t.rs - 10 * B.LOT))
    off = books["no filter"]
    k = c14[off.i.to_numpy()]
    for lab, m in (("all", np.ones(len(off), bool)), ("16-22", (off.date < B.SPLIT).to_numpy()), ("23+", (off.date >= B.SPLIT).to_numpy())):
        x, y = off.rs[k & m], off.rs[~k & m]
        print(f"no-filter trades {lab:6s} chop<50: {len(x)} avg {x.mean():5.0f} | chop>=50: {len(y)} avg {y.mean():5.0f} net {y.sum():9,.0f} | t "
              f"{(x.mean() - y.mean()) / (x.var() / len(x) + y.var() / len(y)) ** 0.5:.2f}")
    print("\nPROFIT EXPECTATION = avg win x P(win) + avg loss x P(loss), Rs per trade, 1 lot after costs")
    for k, t in books.items():
        for w, r in (("10y", t.rs), ("2y", t.rs[t.date >= B.Y2])):
            p, win, loss = (r > 0).mean(), r[r > 0].mean(), r[r <= 0].mean()
            e = p * win + (1 - p) * loss
            print(f"{k:22s} {w:>3s} {win:6.0f} x {p:.3f} + {loss:6.0f} x {1 - p:.3f} = {e:5.0f} | breakeven win {-loss / (win - loss):.1%} | "
                  f"t {r.mean() / r.std() * len(r) ** 0.5:.2f} | per week {e * len(r) / weeks[w]:5.0f}")
    print(pd.DataFrame({k: t.rs.groupby(pd.to_datetime(t.date).dt.year).sum().round() for k, t in books.items()}).to_string())
    print(pd.DataFrame({k: t.rs.groupby(pd.to_datetime(t.date).dt.year).size() for k, t in books.items()}).to_string())


if __name__ == "__main__":
    main()

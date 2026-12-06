"""How well does India VIX predict the NIFTY daily range?

Per day: VIX known before the open (previous close) and at 09:20 (first 5m bar), the implied
1-sd daily move  E = price x VIX/100 / sqrt(252), against the realised high-low range, the
open-to-close move and the close-to-close move. Compared with ATR14 (mean daily range of the
prior 14 days) as a predictor, in-sample 2016-23 and out-of-sample 2024-26.

Run: uv run python backtesting/vix_range/study.py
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

SQ = np.sqrt(252)


def daily() -> pd.DataFrame:
    b = C.spot_bars("NIFTY")
    v = C.vix_series()
    v = v[(v > 5) & (v < 100)]
    g = b.groupby(b.index.date)
    d = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(), "c": g.close.last(), "n": g.size()})
    d = d[d.n >= 60]
    d.index = pd.to_datetime(d.index)
    vg = v.groupby(v.index.date)
    vd = pd.DataFrame({"vix_close": vg.last(), "vix_920": vg.first()})
    vd.index = pd.to_datetime(vd.index)
    d = d.join(vd)
    d["vix_prev"] = d.vix_close.shift(1)
    d["pc"] = d.c.shift(1)
    d["rng"] = (d.h - d.l) / d.pc * 100            # % of prev close
    d["oc"] = (d.c - d.o).abs() / d.o * 100
    d["cc"] = (d.c - d.pc).abs() / d.pc * 100
    d["gap"] = (d.o - d.pc).abs() / d.pc * 100
    tr = pd.concat([d.h - d.l, (d.h - d.pc).abs(), (d.l - d.pc).abs()], axis=1).max(axis=1) / d.pc * 100
    d["atr14"] = tr.rolling(14).mean().shift(1)
    d["e_prev"] = d.vix_prev / SQ                    # implied 1-sd daily move, % (VIX at prior close)
    d["e_920"] = d.vix_920 / SQ
    return d.dropna()


def fit(d, x, y):
    lx, ly = np.log(d[x]), np.log(d[y])
    b, a = np.polyfit(lx, ly, 1)
    return a, b


def r2(d, x, y, a, b):
    ly = np.log(d[y])
    pred = a + b * np.log(d[x])
    return 1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()


def main():
    d = daily()
    d.to_pickle(HERE / "out" / "nifty_daily_vix.pkl")
    tr, te = d[d.index < "2024-01-01"], d[d.index >= "2024-01-01"]
    print(f"days {len(d)}  ({d.index[0].date()} .. {d.index[-1].date()})  train {len(tr)} test {len(te)}")
    print("\n1) realised vs VIX-implied 1-sd move (E = VIX/sqrt(252)), ratio medians and coverage")
    for col in ("cc", "oc", "rng"):
        r = d[col] / d.e_prev
        print(f"  {col:4s} median/E {r.median():.2f}  mean/E {r.mean():.2f}  within 1E {(r <= 1).mean()*100:4.1f}%  "
              f"within 1.5E {(r <= 1.5).mean()*100:4.1f}%  within 2E {(r <= 2).mean()*100:4.1f}%")
    print("  (normal theory for |close-close|: 68% within 1 sd, 95% within 2)")
    print("\n2) predicting the high-low range (log-log fit on train, R2 train/test)")
    for x in ("e_prev", "e_920", "atr14"):
        a, b = fit(tr, x, "rng")
        print(f"  {x:7s} slope {b:.2f}  R2 train {r2(tr, x, 'rng', a, b):.3f}  test {r2(te, x, 'rng', a, b):.3f}")
    X = lambda f: np.column_stack([np.ones(len(f)), np.log(f.e_920), np.log(f.atr14)])  # noqa: E731
    coef, *_ = np.linalg.lstsq(X(tr), np.log(tr.rng), rcond=None)
    for nm, f in (("train", tr), ("test", te)):
        p = X(f) @ coef
        ly = np.log(f.rng)
        print(f"  VIX920+ATR  R2 {nm} {1 - ((ly - p) ** 2).sum() / ((ly - ly.mean()) ** 2).sum():.3f}", end="")
    print(f"   coef {np.round(coef, 2)}")
    print("\n3) range multiple of E (rng / e_920) by year: median, 20th, 80th pct")
    k = (d.rng / d.e_920)
    print(k.groupby(d.index.year).describe(percentiles=[.2, .5, .8])[["count", "20%", "50%", "80%"]].round(2).to_string())
    print("\n4) by VIX bucket (09:20 VIX): realised range % and range in points (avg NIFTY level)")
    bk = pd.cut(d.vix_920, [0, 11, 13, 15, 17, 20, 25, 100])
    t = d.groupby(bk, observed=True).agg(days=("rng", "size"), E_pct=("e_920", "mean"), rng_pct=("rng", "mean"),
                                          rng_med=("rng", "median"), cc_pct=("cc", "mean"))
    t["rng_pts_at_26000"] = (t.rng_pct / 100 * 26000).round(0)
    t["rng/E"] = (t.rng_pct / t.E_pct).round(2)
    print(t.round(2).to_string())
    print("\n5) rule of thumb check: range <= 2 x E on how many days (E from 09:20 VIX)")
    for m in (1.5, 2.0, 2.5, 3.0):
        print(f"  {m}xE: {(k <= m).mean()*100:5.1f}%   (2024+ {((te.rng / te.e_920) <= m).mean()*100:5.1f}%)")


if __name__ == "__main__":
    main()

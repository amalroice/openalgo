"""Trend-pullback search (buy dips in an uptrend, sell rallies in a downtrend) on back-adjusted MCX futures.

Entry: close beyond SMA(T) (trend) and RSI(n) stretched against it (< x long, > 100-x short);
fill at the next candle's open. Exit at the next open after: close crosses back over
SMA(e) (or RSI(n) recovers past 50+/-r), or after max_bars candles; optional ATR stop
(intrabar, gap -> open). Cost 0.025% a round trip. Train 2016-2023, test 2024-2026.

Run:  uv run python backtesting/gold_swing/pullback_search.py NATURALGAS
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swing as S  # noqa: E402


def bars(d: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf in ("D", "1h", "4h"):
        return S.bars(d, tf)
    mins = {"2h": 120}[tf]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    m = (d.index.hour - 9) * 60 + d.index.minute
    key = pd.Series(pd.to_datetime(d.index.date), index=d.index) + pd.to_timedelta((m // mins) * mins + 540, "min")
    return d.groupby(key.to_numpy()).agg(agg)


def stats(p):
    if len(p) == 0:
        return 0, np.nan, np.nan
    gl = -p[p < 0].sum()
    return len(p), (p > 0).mean() * 100, (p[p > 0].sum() / gl) if gl > 0 else np.inf


def main() -> None:
    name = sys.argv[1]
    d = S.continuous(name)
    days = pd.Series(pd.to_datetime(sorted(set(d.index.date))))
    wk = {w: ((days >= a) & (days <= b)).sum() / 5 for w, (a, b) in (("tr", S.TRAIN), ("te", S.TEST))}
    rows = []
    for tf in ("1h", "2h", "4h", "D"):
        b = bars(d, tf)
        o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        a = S.atr(h, lo, c)
        idx = pd.to_datetime(pd.Index(b.index).normalize())
        smas = {n: S.sma(c, n) for n in (5, 10, 20, 50, 100, 200)}
        rsis = {n: S.rsi(c, n) for n in (2, 3, 5)}
        for T, rn, x, ex, mb, sk, dirs in itertools.product(
                (20, 50, 100, 200), (2, 3, 5), (5, 10, 15, 20, 25, 30), ("sma5", "sma10", "rsi60", "rsi70"),
                (5, 10, 20), (0.0, 2.0, 3.0), ("L", "S", "LS")):
            st, r = smas[T], rsis[rn]
            up, dn = c > st, c < st
            el = up & (r < x) & (dirs != "S")
            es = dn & (r > 100 - x) & (dirs != "L")
            if ex.startswith("sma"):
                e = smas[int(ex[3:])]
                xl, xs = c > e, c < e
            else:
                lvl = int(ex[3:])
                xl, xs = r > lvl, r < 100 - lvl
            p, ei = S.sim(o, h, lo, c, a, el, es, xl, xs, 0.0, sk, 0.0, mb, S.COST)
            if len(p) < 40:
                continue
            dt = idx[ei]
            row = {"tf": tf, "T": T, "rsi": rn, "x": x, "exit": ex, "max": mb, "stop": sk, "dir": dirs}
            for w, (aa, bb) in (("tr", S.TRAIN), ("te", S.TEST)):
                m = (dt >= aa) & (dt <= bb)
                n, win, pf = stats(p[m])
                row.update({f"{w}_n": n, f"{w}_win": round(win, 1), f"{w}_pf": round(pf, 2),
                            f"{w}_tpw": round(n / wk[w], 2)})
            yrs = pd.Series(p).groupby(dt.year).sum()
            row["yrs"] = f"{int((yrs > 0).sum())}/{len(yrs)}"
            row["minpf"] = min(row["tr_pf"], row["te_pf"])
            rows.append(row)
        sys.stdout.write(f"{tf} done, {len(rows)} rows\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows)
    (HERE / "out").mkdir(exist_ok=True)
    df.to_csv(HERE / "out" / f"{name}_pullback.csv", index=False)
    both60 = (df.tr_win >= 60) & (df.te_win >= 60)
    ok = both60 & (df.minpf >= 1.6)
    sys.stdout.write(f"\n{len(df)} configs with >= 40 trades; win >= 60 both: {int(both60.sum())}; "
                     f"+ PF >= 1.6 both: {int(ok.sum())}\n")
    cols = ["tf", "T", "rsi", "x", "exit", "max", "stop", "dir", "tr_n", "tr_win", "tr_pf", "tr_tpw",
            "te_n", "te_win", "te_pf", "te_tpw", "yrs"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        sys.stdout.write("\nBest min PF with win >= 60 in both (>= 0.5 trades/week both):\n")
        q = df[both60 & (df.tr_tpw >= 0.5) & (df.te_tpw >= 0.5)].sort_values("minpf", ascending=False)
        sys.stdout.write(q[cols].head(25).to_string(index=False) + "\n")
        sys.stdout.write("\nBest min PF with win >= 60 in both, >= 1 trade/week both:\n")
        q = df[both60 & (df.tr_tpw >= 1) & (df.te_tpw >= 1)].sort_values("minpf", ascending=False)
        sys.stdout.write(q[cols].head(15).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

"""Trend-pullback search on lower timeframes (5m, 15m, 30m, 1h) - same idea as pullback_search.py.

Entry: close beyond SMA(T) and RSI(n) stretched against it (< x long, > 100-x short), fill at
the next candle's open. Exit at the next open after: close back over SMA(e) / RSI(n) past
the exit level, or max_bars candles; optional ATR stop (intrabar, gap -> open).
flat=1: intraday only - no entry signal on the day's last 2 candles, and an open position
exits at the open of the day's last candle (MIS-style).
Scored with cost 0.025% a round trip AND with 2 extra ticks of slippage (SLIP_PCT, ~0.06% at
natgas Rs 330, tick 0.1). Train 2016-2023, test 2024-2026.

Run:  uv run python backtesting/gold_swing/pullback_ltf.py NATURALGAS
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

SLIP_PCT = 0.06
TFS = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}


def bars(d: pd.DataFrame, mins: int) -> pd.DataFrame:
    if mins == 5:
        return d[["open", "high", "low", "close", "volume"]].copy()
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
    tfs = sys.argv[2:] or list(TFS)
    d = S.continuous(name)
    days = pd.Series(pd.to_datetime(sorted(set(d.index.date))))
    wk = {w: ((days >= a) & (days <= b)).sum() / 5 for w, (a, b) in (("tr", S.TRAIN), ("te", S.TEST))}
    rows = []
    for tf in tfs:
        b = bars(d, TFS[tf])
        o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        a = S.atr(h, lo, c)
        idx = pd.to_datetime(pd.Index(b.index).normalize())
        day = idx.to_numpy()
        last = np.r_[day[1:] != day[:-1], True]           # day's last candle
        last2 = last | np.r_[last[1:], False]             # last 2 candles
        smas = {n: S.sma(c, n) for n in (5, 10, 20, 50, 100, 200)}
        rsis = {n: S.rsi(c, n) for n in (2, 3, 5)}
        for T, rn, x, ex, mb, sk, dirs, flat in itertools.product(
                (20, 50, 100, 200), (2, 3, 5), (5, 10, 15, 20, 25, 30), ("sma5", "sma10", "rsi60", "rsi70"),
                (10, 20, 40), (0.0, 2.0, 3.0), ("L", "S", "LS"), (0, 1)):
            st, r = smas[T], rsis[rn]
            el = (c > st) & (r < x) & (dirs != "S")
            es = (c < st) & (r > 100 - x) & (dirs != "L")
            if ex.startswith("sma"):
                e = smas[int(ex[3:])]
                xl, xs = c > e, c < e
            else:
                lvl = int(ex[3:])
                xl, xs = r > lvl, r < 100 - lvl
            if flat:
                el, es = el & ~last2, es & ~last2
                # signal on the second-last candle -> exit at the last candle's open
                pre = np.r_[last[1:], False]
                xl, xs = xl | pre, xs | pre
            p, ei = S.sim(o, h, lo, c, a, el, es, xl, xs, 0.0, sk, 0.0, mb, S.COST)
            if len(p) < 100:
                continue
            dt = idx[ei]
            row = {"tf": tf, "T": T, "rsi": rn, "x": x, "exit": ex, "max": mb, "stop": sk, "dir": dirs,
                   "flat": flat}
            for w, (aa, bb) in (("tr", S.TRAIN), ("te", S.TEST)):
                m = (dt >= aa) & (dt <= bb)
                n, win, pf = stats(p[m])
                _, wins, pfs = stats(p[m] - SLIP_PCT)
                row.update({f"{w}_n": n, f"{w}_win": round(win, 1), f"{w}_pf": round(pf, 2),
                            f"{w}_winS": round(wins, 1), f"{w}_pfS": round(pfs, 2),
                            f"{w}_tpw": round(n / wk[w], 2), f"{w}_avg": round(p[m].mean(), 3)})
            yrs = pd.Series(p - SLIP_PCT).groupby(dt.year).sum()
            row["yrsS"] = f"{int((yrs > 0).sum())}/{len(yrs)}"
            row["minpf"] = min(row["tr_pf"], row["te_pf"])
            row["minpfS"] = min(row["tr_pfS"], row["te_pfS"])
            rows.append(row)
        sys.stdout.write(f"{tf} done, {len(rows)} rows\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows)
    (HERE / "out").mkdir(exist_ok=True)
    df.to_csv(HERE / "out" / f"{name}_pullback_ltf.csv", index=False)
    cols = ["tf", "T", "rsi", "x", "exit", "max", "stop", "dir", "flat", "tr_n", "tr_win", "tr_pf", "tr_pfS",
            "tr_tpw", "te_n", "te_win", "te_pf", "te_pfS", "te_tpw", "te_avg", "yrsS"]
    w60 = (df.tr_winS >= 60) & (df.te_winS >= 60)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        for tf in tfs:
            q = df[df.tf == tf]
            sys.stdout.write(f"\n=== {tf}: {len(q)} configs; win>=60 + PF>=1.6 both, after slippage: "
                             f"{int((w60 & (df.minpfS >= 1.6) & (df.tf == tf)).sum())}; PF>=1.3 both after slip: "
                             f"{int(((df.minpfS >= 1.3) & (df.tf == tf)).sum())}\n")
            for tpw in (1, 3):
                z = q[(q.tr_tpw >= tpw) & (q.te_tpw >= tpw)].sort_values("minpfS", ascending=False)
                sys.stdout.write(f"-- best min PF after slippage, >= {tpw} trades/week in both:\n")
                sys.stdout.write(z[cols].head(8).to_string(index=False) + "\n")
            z = q[w60 & (q.tr_tpw >= 1) & (q.te_tpw >= 1)].sort_values("minpfS", ascending=False)
            sys.stdout.write("-- win >= 60 after slippage both, >= 1/week, best min PF:\n")
            sys.stdout.write(z[cols].head(8).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

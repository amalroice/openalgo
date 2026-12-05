"""Intraday mean-reversion / pullback search on MCX gold, silver, crude, natural gas (flat by close).

Bars: back-adjusted 5m (swing.continuous) resampled to 5m/15m/30m from the 09:00 anchor.
Entry at the next candle's open when (optional) trend filter close vs SMA(T) agrees and RSI(n)
is stretched (< x long, > 100-x short), only inside the session window (ALL, IN = 09:00-17:00,
EVE = 17:00 onward) and never on the day's last 2 candles. Exit at the next open after RSI(n)
crosses the exit level / close crosses SMA5, after max_bars candles, at an optional ATR stop
(intrabar, gap -> open), and in any case at the open of the day's last candle.
P&L in percent of price after COST (0.025%) plus SLIP (2 ticks a round trip, at least 0.02%).

Windows: train 2016-2023 (selection), test 2024-2026, full 2016-2026.

Run:  uv run python backtesting/mcx_intraday/intraday_search.py NATURALGAS
Output: out/<NAME>_intraday.csv
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gold_swing"))
import swing as S  # noqa: E402

TICK = {"GOLD": 1.0, "SILVER": 1.0, "CRUDEOIL": 1.0, "NATURALGAS": 0.1}
TFS = (5, 15, 30)
TEST_START = np.datetime64("2024-01-01")


def bars(d: pd.DataFrame, mins: int) -> pd.DataFrame:
    if mins == 5:
        return d[["open", "high", "low", "close"]].copy()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    m = (d.index.hour - 9) * 60 + d.index.minute
    key = pd.Series(pd.to_datetime(d.index.date), index=d.index) + pd.to_timedelta((m // mins) * mins + 540, "min")
    return d.groupby(key.to_numpy()).agg(agg)


def slip_pct(name: str) -> float:
    """2 ticks at the real (unadjusted) median price of the last ~2 years."""
    raw = pd.read_parquet(S.READY / f"{name}_5m.parquet", columns=["close"])
    px = float(raw["close"].iloc[-40000:].median())
    return max(2 * TICK[name] / px * 100, 0.02)


def prepare(d: pd.DataFrame, mins: int):
    b = bars(d, mins)
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    idx = pd.DatetimeIndex(b.index)
    day = idx.normalize().to_numpy()
    last = np.r_[day[1:] != day[:-1], True]
    pre = np.r_[last[1:], False]                     # second-last candle: exit fills at the last open
    mins_of_day = (idx.hour - 9) * 60 + idx.minute
    win = {"ALL": np.ones(len(c), bool), "IN": mins_of_day < 480, "EVE": mins_of_day >= 480}
    return {"o": o, "h": h, "lo": lo, "c": c, "a": S.atr(h, lo, c), "day": day, "last2": last | pre, "pre": pre, "win": win,
                "smas": {n: S.sma(c, n) for n in (5, 20, 50, 100, 200)}, "rsis": {n: S.rsi(c, n) for n in (2, 3)}}


def signals(P, T, rn, x, ex, sess, dirs):
    c, r = P["c"], P["rsis"][rn]
    ok = P["win"][sess] & ~P["last2"]
    if T:
        up, dn = c > P["smas"][T], c < P["smas"][T]
    else:
        up = dn = np.ones(len(c), bool)
    el = up & (r < x) & ok & (dirs != "S")
    es = dn & (r > 100 - x) & ok & (dirs != "L")
    if ex == "sma5":
        xl, xs = c > P["smas"][5], c < P["smas"][5]
    else:
        lvl = int(ex[3:])
        xl, xs = r > lvl, r < 100 - lvl
    return el, es, xl | P["pre"], xs | P["pre"]


def run(P, cfg, cost):
    T, rn, x, ex, mb, sk, sess, dirs = cfg
    el, es, xl, xs = signals(P, T, rn, x, ex, sess, dirs)
    p, ei = S.sim(P["o"], P["h"], P["lo"], P["c"], P["a"], el, es, xl, xs, 0.0, sk, 0.0, mb, cost)
    return p, P["day"][ei]


GRID = list(itertools.product((0, 20, 50, 200), (2, 3), (5, 10, 15, 20, 25), ("rsi50", "rsi60", "rsi70", "sma5"),
                              (6, 12, 24), (0.0, 1.5, 3.0), ("ALL", "IN", "EVE"), ("L", "S", "LS")))
COLS = ("T", "rsi", "x", "exit", "max", "stop", "sess", "dir")


def stats(p):
    n = len(p)
    if n == 0:
        return 0, np.nan, np.nan
    gl = -p[p < 0].sum()
    return n, (p > 0).mean() * 100, (p[p > 0].sum() / gl) if gl > 0 else np.inf


def main() -> None:
    name = sys.argv[1]
    d = S.continuous(name)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    cost = S.COST + slip_pct(name)
    days = np.array(sorted(set(d.index.normalize().to_numpy())))
    wk_tr = (days < TEST_START).sum() / 5
    wk_te = (days >= TEST_START).sum() / 5
    sys.stdout.write(f"{name}: cost+slip {cost:.3f}% a round trip, {len(GRID)} configs x {len(TFS)} TFs\n")
    rows = []
    for mins in TFS:
        P = prepare(d, mins)
        for cfg in GRID:
            p, dt = run(P, cfg, cost)
            if len(p) < 150:
                continue
            te = dt >= TEST_START
            n1, w1, f1 = stats(p[~te])
            n2, w2, f2 = stats(p[te])
            n3, w3, f3 = stats(p)
            rows.append((mins, *cfg, n1, round(w1, 1), round(f1, 2), round(n1 / wk_tr, 2),
                         n2, round(w2, 1), round(f2, 2), round(n2 / wk_te, 2), round(w3, 1), round(f3, 2)))
        sys.stdout.write(f"  {mins}m done, {len(rows)} rows\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows, columns=["tf", *COLS, "tr_n", "tr_win", "tr_pf", "tr_tpw",
                                     "te_n", "te_win", "te_pf", "te_tpw", "all_win", "all_pf"])
    (HERE / "out").mkdir(exist_ok=True)
    df.to_csv(HERE / "out" / f"{name}_intraday.csv", index=False)
    sel = df[(df.tr_win >= 60) & (df.tr_pf >= 1.25)]
    ok = sel[(sel.te_win >= 60) & (sel.te_pf >= 1.5) & (sel.all_pf >= 1.25)]
    sys.stdout.write(f"{len(df)} configs; train win>=60 & PF>=1.25: {len(sel)}; of those, test win>=60 & "
                     f"PF>=1.5 & 10y PF>=1.25: {len(ok)}\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        sys.stdout.write(sel.sort_values("tr_pf", ascending=False).head(15).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

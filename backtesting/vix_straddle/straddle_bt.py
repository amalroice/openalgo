"""Intraday NIFTY short ATM straddle driven by the 09:20 VIX expected-range print.

Entry 09:20 (close of the 09:15 bar): sell ATM CE + PE, nearest weekly expiry (Thursday to 2025-08,
Tuesday from 2025-09; a holiday moves it to the previous trading day), 1 lot (65).
E = 09:15 open x VIX / 100 / sqrt(252). Exits:
  range stop   NIFTY trades outside open +/- m x E -> buy back both legs at that level
  premium stop combined premium >= (1 + p) x entry premium (checked on 5m closes)
  time         15:15
Options are MODELLED (no option history): Black-Scholes, IV = India VIX x IV_SCALE at each bar,
r 6.5%. Costs: Rs 20 x 4 orders, STT 0.1% of sell premium (0.15% from 2026-04-01), exchange 0.035%
of premium turnover, SLIP points of premium per leg per side.

Run: uv run python backtesting/vix_straddle/straddle_bt.py [start] [end] [calendar|trading]
"""

from __future__ import annotations

import sys
from datetime import time as dtime
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "futures_underlying"))
START = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2024-12-06")
END = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-12-04")
CLOCK_ARG = sys.argv[3] if len(sys.argv) > 3 else "calendar"
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402

LOT, STEP, SLIP = 65, 50, 1.0
IV_SCALE = 1.0
YEAR = 365 * 86400
CLOCK = "calendar"          # or "trading": variance time, 252 days a year
OVERNIGHT_W = 0.47          # share of a day's variance at the open (2024-12..2026-12 NIFTY)
TRADING = set()


def t_years(now: pd.Timestamp, exp: pd.Timestamp) -> float:
    """Time to expiry in years on the chosen clock."""
    if CLOCK == "calendar":
        return max((exp - now).total_seconds(), 60) / YEAR
    o, c = dtime(9, 15), dtime(15, 30)
    days, d = 0.0, now.normalize()
    mins = lambda t: t.hour * 60 + t.minute  # noqa: E731
    sess = mins(c) - mins(o)
    # rest of today
    left = max(0, min(mins(c), mins(exp.time()) if exp.normalize() == d else mins(c)) - max(mins(now.time()), mins(o)))
    days += (1 - OVERNIGHT_W) * left / sess
    d += timedelta(days=1)
    while d <= exp.normalize():
        if d.date() in TRADING or d.weekday() < 5:
            days += 1.0 if d < exp.normalize() else OVERNIGHT_W + (1 - OVERNIGHT_W) * (mins(exp.time()) - mins(o)) / sess
        d += timedelta(days=1)
    return max(days, 1 / 375) / 252


def weekly_expiry(day: pd.Timestamp, trading: set) -> pd.Timestamp:
    wd = 3 if day < pd.Timestamp("2025-09-01") else 1
    d = day + timedelta(days=(wd - day.weekday()) % 7)
    e = d
    while e.date() not in trading and e > day:
        e -= timedelta(days=1)
    if e < day:  # should not happen
        e = day
    return e.normalize() + timedelta(hours=15, minutes=30)


def straddle(s, k, t_left, v):
    return C.bs(s, k, t_left, v, True) + C.bs(s, k, t_left, v, False)


def run(days, vix, trading, m=None, prem=None, center="open", vix_min=None, iv_scale=IV_SCALE):
    rows = []
    for day, g in days:
        if len(g) < 60:
            continue
        o = float(g.open.iloc[0])
        t0 = g.index[0]
        v0 = vix.asof(t0)
        if not (5 < v0 < 100) or (vix_min is not None and v0 < vix_min):
            continue
        ts = pd.Timestamp(day)
        exp = weekly_expiry(ts, trading)
        e_pts = o * v0 / 100 / np.sqrt(252)
        entry_s = float(g.close.iloc[0])
        k = round(entry_s / STEP) * STEP
        t_in = t0.tz_localize(None) + timedelta(minutes=5)
        iv = lambda t: max(vix.asof(t), 5) / 100 * iv_scale  # noqa: E731
        p_in = straddle(entry_s, k, t_years(t_in, exp), v0 / 100 * iv_scale)
        c = o if center == "open" else entry_s
        hi = c + m * e_pts if m is not None else np.inf
        lo = c - m * e_pts if m is not None else -np.inf
        exit_s, t_out, why = None, None, "time"
        for stamp, b in g.iloc[1:].iterrows():
            close_t = stamp.tz_localize(None) + timedelta(minutes=5)
            if b.high >= hi or b.low <= lo:
                lvl = hi if b.high >= hi else lo
                exit_s = max(b.open, lvl) if lvl == hi else min(b.open, lvl)
                t_out, why = close_t - timedelta(minutes=2.5), "range"
                break
            if prem is not None:
                p = straddle(float(b.close), k, t_years(close_t, exp), iv(stamp))
                if p >= (1 + prem) * p_in:
                    exit_s, t_out, why = float(b.close), close_t, "premium"
                    break
            if close_t.time() >= dtime(15, 15):
                exit_s, t_out = float(b.close), close_t
                break
        if exit_s is None:
            exit_s, t_out = float(g.close.iloc[-1]), g.index[-1].tz_localize(None) + timedelta(minutes=5)
        p_out = straddle(exit_s, k, t_years(pd.Timestamp(t_out), exp),
                         iv(pd.Timestamp(t_out).tz_localize("Asia/Kolkata") - timedelta(minutes=5)))
        sell, buy = p_in - 2 * SLIP, p_out + 2 * SLIP
        stt = 0.0015 if ts >= pd.Timestamp("2026-04-01") else 0.001
        rs = (sell - buy) * LOT - 80 - stt * sell * LOT - 0.00035 * (sell + buy) * LOT
        rows.append({"day": ts, "vix": v0, "E": e_pts, "prem_in": p_in, "prem_out": p_out, "why": why,
                     "expiry_day": ts.date() == exp.date(), "dte": (exp.normalize() - ts).days,
                     "move_E": abs(float(g.close.iloc[-1]) - o) / e_pts, "rs": rs})
    return pd.DataFrame(rows)


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def stats(t):
    x = t.rs
    dd = (x.cumsum() - x.cumsum().cummax()).min()
    return (f"{len(x):4d}  win {100 * (x > 0).mean():4.1f}%  PF {pf(x):4.2f}  net Rs {x.sum():9,.0f}  "
            f"avg {x.mean():6,.0f}  maxDD {dd:9,.0f}")


def main():
    bars = C.spot_bars("NIFTY")
    vix = C.vix_series()
    vix = vix[(vix > 5) & (vix < 100)]
    vix.index = vix.index.tz_localize(None) if vix.index.tz is None else vix.index
    global CLOCK
    CLOCK = CLOCK_ARG
    trading = set(bars.index.date)
    TRADING.update(trading)
    sel = bars[(bars.index.tz_localize(None) >= START) & (bars.index.tz_localize(None) < END + timedelta(days=1))]
    days = list(sel.groupby(sel.index.date))
    vixn = vix.copy()
    vixn.index = vixn.index.tz_convert("Asia/Kolkata").tz_localize(None)

    class V:  # asof on naive or aware stamps
        @staticmethod
        def asof(t):
            t = pd.Timestamp(t)
            return vixn.asof(t.tz_localize(None) if t.tz is not None else t)

    print(f"NIFTY short ATM straddle 09:20 -> 15:15, {days[0][0]} .. {days[-1][0]}, 1 lot, modelled options, {CLOCK} clock")
    res = {}
    for lbl, kw in [("no stop (hold to 15:15)", {}),
                    ("range stop open +/- 0.5 E", {"m": 0.5}), ("range stop open +/- 0.75 E", {"m": 0.75}),
                    ("range stop open +/- 1.0 E", {"m": 1.0}), ("range stop open +/- 1.25 E", {"m": 1.25}),
                    ("range stop open +/- 1.5 E", {"m": 1.5}), ("range stop entry +/- 1.0 E", {"m": 1.0, "center": "entry"}),
                    ("premium stop +25%", {"prem": 0.25}), ("premium stop +50%", {"prem": 0.5}),
                    ("range 1.0 E + premium 25%", {"m": 1.0, "prem": 0.25})]:
        t = run(days, V, trading, **kw)
        res[lbl] = t
        print(f"  {lbl:30s} {stats(t)}")
    pd.to_pickle(res, HERE / f"out_straddle_{CLOCK}.pkl")
    best = "range stop open +/- 1.0 E"
    t = res[best]
    print(f"\n[{best}] by 09:20 VIX bucket")
    for k, g in t.groupby(pd.cut(t.vix, [0, 11, 13, 15, 17, 20, 100]), observed=True):
        print(f"  VIX {str(k):12s} {stats(g)}")
    print(f"\n[{best}] expiry day vs other days")
    for k, g in t.groupby("expiry_day"):
        print(f"  {'expiry day' if k else 'other days':12s} {stats(g)}")
    print(f"\n[{best}] exits: " + ", ".join(f"{k} {v}" for k, v in t.why.value_counts().items()))
    print(f"\n[{best}] month by month")
    for k, g in t.groupby(t.day.dt.strftime("%Y-%m")):
        print(f"  {k}  {stats(g)}")
    print("\nIV sensitivity (no stop / range 1.0 E): entry and exit IV = VIX x scale")
    for sc in (0.9, 1.1):
        a, b = run(days, V, trading, iv_scale=sc), run(days, V, trading, m=1.0, iv_scale=sc)
        print(f"  scale {sc}: no stop {stats(a)}\n             1.0 E   {stats(b)}")


if __name__ == "__main__":
    main()

"""Stress test of the pick from research_win50.py (BANKNIFTY 1m, 2026-12-01).

Pick: box 0.12%, VIX > 13, signal bar range >= 1.5 ATR, close in the trade-side
half of today's range (day position >= 0.5), box <= 2 ATR, entries 09:30..12:30,
stop 1.5 x initial risk, no target, lock +0.75R -> stop at +0.25R, 15:00 exit.

Checks: per year, per side, costs 5/10/15, extra stop slippage, wick variants,
and a one-at-a-time neighbourhood of every parameter.

Run: uv run python backtesting/bnf_cluster_1m/check_win50.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import research as R
import research_win50 as W

PICK = dict(box=0.0012, vix=13.0, wick=1.01, bar_atr=1.5, daypos=0.5, box_atr=2.0,
            entry_to=12 * 60 + 30, stop=1.5, tgt=0.0, lock_at=0.75, lock_to=0.25, max_bars=0)
LOT = 30  # BANKNIFTY lot size


def setup():
    b1 = R.load_1m()
    v = pd.read_parquet(R.VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)
    return R.bars_for(b1, 1, v)


_C = {}


def cands(B, box):
    if box not in _C:
        ci, cd, cbh, cbl, cdp, cs = R.candidates(B["day"], B["h"], B["l"], B["c"], B["atr"], box, 4)
        h, l, c, atr = B["h"][ci], B["l"][ci], B["c"][ci], B["atr"][ci]  # noqa: E741
        rng = h - l
        _C[box] = dict(
            ci=ci, cd=cd, cbh=cbh, cbl=cbl, cs=cs, daypos=cdp,
            wick=np.nan_to_num(np.where(cd == 1, h - c, c - l) / np.where(rng > 0, rng, np.nan), nan=1.0),
            bar_atr=rng / atr, box_atr=(cbh - cbl) / atr, vix=B["vix"][ci],
        )
    return _C[box]


def trades(B, p, cost=5.0, slip=0.0):
    t = cands(B, p["box"])
    ex = np.array([[p["stop"], p["tgt"], p["lock_at"], p["lock_to"], p["max_bars"]]], float)
    g, xb = W.simulate(t["ci"], t["cd"], t["cbh"], t["cbl"], B["day"], B["mins"], B["o"], B["h"],
                       B["l"], B["c"], B["atr"], ex, R.SQUARE_OFF, R.MAX_RISK_ATR)
    keep = ((t["wick"] <= p["wick"]) & (t["bar_atr"] >= p["bar_atr"]) & (t["daypos"] >= p["daypos"])
            & (t["box_atr"] <= p["box_atr"]) & (t["vix"] > p["vix"]))
    cday, emin = B["day"][t["ci"]], B["mins"][t["ci"] + 1]
    take = R.select(t["ci"], t["cs"], cday, emin, keep, xb[0], 2, p["entry_to"])
    ci = t["ci"][take]
    gross = g[0][take]
    xbar = xb[0][take]
    d = t["cd"][take]
    # a stop exit is any exit that is not the 15:00 close: charge extra slippage there
    stopped = B["mins"][xbar] < R.SQUARE_OFF - 1
    df = pd.DataFrame({
        "date": pd.to_datetime(B["days"][cday[take]]),
        "entry_time": B["idx"][ci + 1], "exit_time": B["idx"][xbar],
        "dir": np.where(d == 1, "long", "short"), "entry": B["o"][ci + 1],
        "gross": gross, "net": gross - cost - np.where(stopped, slip, 0.0),
    })
    return df


def summ(df, days):
    net = df.net
    curve = net.cumsum()
    streak = (net <= 0).astype(int)
    longest = streak.groupby((streak != streak.shift()).cumsum()).sum().max()
    return {
        "n": len(df), "wk": round(len(df) / (days / 5), 2), "win%": round(100 * (net > 0).mean(), 1),
        "PF": round(R.pf(net), 2), "avg": round(net.mean(), 1),
        "avg_win": round(net[net > 0].mean(), 1), "avg_loss": round(net[net <= 0].mean(), 1),
        "net": round(net.sum()), "maxDD": round(float((curve - curve.cummax()).min())),
        "lose_run": int(longest),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    B = setup()
    days = len(B["days"])
    is_days = sum(1 for d in B["days"] if d < R.OOS_FROM)
    t = trades(B, PICK)
    t.to_csv(R.OUT / "trades_win50_pick.csv", index=False)
    oos = t.date.dt.date >= R.OOS_FROM
    print("PICK", PICK)
    print(pd.DataFrame([{"set": "all", **summ(t, days)}, {"set": "IS 2020-23", **summ(t[~oos], is_days)},
                        {"set": "OOS 2024-26", **summ(t[oos], days - is_days)}]).to_string(index=False))
    yrs = []
    for y, g in t.groupby(t.date.dt.year):
        nd = sum(1 for d in B["days"] if d.year == y)
        yrs.append({"year": y, **summ(g, nd)})
    print("\nby year:\n" + pd.DataFrame(yrs).to_string(index=False))
    print("\nby side:\n" + pd.DataFrame([{"side": s, **summ(g, days)} for s, g in t.groupby("dir")]).to_string(index=False))
    print("\nlast 12 months by month:")
    last = t[t.date >= "2025-12-01"]
    print(last.groupby(last.date.dt.to_period("M")).net.agg(["size", "sum", lambda x: round(100 * (x > 0).mean())]).round(0).to_string())
    print("\ncost / stop slippage stress:")
    rows = []
    for cost in (5, 10, 15):
        for slip in (0, 5, 10):
            rows.append({"cost": cost, "stop_slip": slip, **summ(trades(B, PICK, cost, slip), days)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nneighbourhood (one change at a time):")
    alts = {
        "box": (0.0005, 0.0007, 0.0010, 0.0015), "bar_atr": (1.0, 1.25, 1.75, 2.0),
        "daypos": (0.0, 0.3, 0.6, 0.7), "box_atr": (1.5, 3.0, 99.0), "vix": (0.0, 12.0, 14.0),
        "wick": (0.0, 0.1, 0.2, 0.35), "entry_to": (11 * 60 + 30, 13 * 60 + 30, 14 * 60 + 30),
        "stop": (1.0, 1.25, 1.75, 2.0), "lock_at": (0.5, 0.6, 0.9, 1.0), "lock_to": (0.1, 0.15, 0.35, 0.5),
    }
    rows = []
    for k, vals in alts.items():
        for v in vals:
            p = {**PICK, k: v}
            tt = trades(B, p)
            o = tt.date.dt.date >= R.OOS_FROM
            rows.append({"change": f"{k}={v}", **summ(tt, days), "IS_PF": round(R.pf(tt.net[~o]), 2),
                         "OOS_PF": round(R.pf(tt.net[o]), 2)})
    print(pd.DataFrame(rows).to_string(index=False))

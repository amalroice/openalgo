"""Skip a trade when its stop is wider than the average loss (user, 2026-12-01).

Rule under test: the "cut" exit (research_loss.py: stop 2R, lock +0.75R -> +0.25R,
time stop bar 15 if best < +0.1R, tighten to 1R at bar 20) on the "new" filters.
Skip the signal when the initial stop distance (points from entry, plus the
10 pt cost) exceeds the average loss, where the average loss is
    rolling : |mean net| of the last N losing trades actually taken (known at
              the signal, no look-ahead); before N losses, the trade is taken
    fixed   : a fixed number of points (for reference)
A skipped signal does not block later signals.

Run: uv run python backtesting/bnf_cluster_1m/skip_wide_sl.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import check_win50 as C
import research as R
import research_loss as RL

COST = 10.0
EXIT = (2.0, 0.75, 0.25, 15, 0.1, 0, 0, 20, 1.0, 0)


def setup():
    B = C.setup()
    P = C.PICK
    t = C.cands(B, P["box"])
    keep = ((t["wick"] <= P["wick"]) & (t["bar_atr"] >= P["bar_atr"]) & (t["daypos"] >= P["daypos"])
            & (t["box_atr"] <= P["box_atr"]) & (t["box_atr"] >= 1.08) & (t["vix"] > P["vix"]))
    ci = t["ci"][keep]
    cd = t["cd"][keep]
    g, xb = RL.simulate(ci, cd, t["cbh"][keep], t["cbl"][keep], B["day"], B["mins"], B["o"], B["h"], B["l"],
                        B["c"], B["atr"], np.array([EXIT], float), R.SQUARE_OFF, R.MAX_RISK_ATR)
    entry = B["o"][ci + 1]
    cap = R.MAX_RISK_ATR * B["atr"][ci]
    s0 = np.where(cd == 1, np.maximum(t["cbl"][keep], entry - cap), np.minimum(t["cbh"][keep], entry + cap))
    r0 = np.abs(entry - s0)
    c = pd.DataFrame({
        "i": ci, "start": t["cs"][keep], "day": B["day"][ci], "emin": B["mins"][ci + 1],
        "date": pd.to_datetime(B["days"][B["day"][ci]]), "dir": np.where(cd == 1, "long", "short"),
        "entry_time": B["idx"][ci + 1], "exit_time": B["idx"][xb[0]], "xbar": xb[0],
        "sl_pts": EXIT[0] * r0, "net": g[0] - COST,
    })
    return B, c[np.isfinite(c.net)].reset_index(drop=True)


def pick(c, rule, param, entry_to=C.PICK["entry_to"]):
    """Sequential selection with the skip rule; returns the taken rows."""
    taken, losses = [], []
    last_exit, cur, n_today = -1, -1, 0
    for r in c.itertuples():
        if r.day != cur:
            cur, n_today = r.day, 0
        if r.start <= last_exit or n_today >= 2 or not (R.ENTRY_FROM <= r.emin <= entry_to):
            continue
        if rule == "rolling" and len(losses) >= param:
            if r.sl_pts + COST > -np.mean(losses[-param:]):
                continue
        if rule == "fixed" and r.sl_pts + COST > param:
            continue
        taken.append(r.Index)
        n_today += 1
        last_exit = r.xbar
        if r.net <= 0:
            losses.append(r.net)
    return c.loc[taken]


def summ(x, sessions):
    n = x.net
    m = x.groupby(x.date.dt.to_period("M")).net.sum()
    oos = x.date >= pd.Timestamp(R.OOS_FROM)
    return {"trades": len(x), "per_wk": round(len(x) / (sessions / 5), 2), "win%": round(100 * (n > 0).mean(), 1),
            "avg_win": round(n[n > 0].mean(), 1), "avg_loss": round(n[n <= 0].mean(), 1), "PF": round(R.pf(n), 2),
            "IS_PF": round(R.pf(n[~oos]), 2), "OOS_PF": round(R.pf(n[oos]), 2),
            "PF_2026": round(R.pf(n[x.date.dt.year == 2026]), 2), "net": round(n.sum()),
            "lose_months": f"{(m < 0).sum()}/{len(m)}",
            "maxDD": round(float((n.cumsum() - n.cumsum().cummax()).min()))}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    B, c = setup()
    sessions = len(B["days"])
    base = pick(c, None, None)
    print("stop distance (pts) of the trades the current rule takes:")
    print(base.sl_pts.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_string())
    print("\nnet by stop-distance bucket:")
    b = pd.cut(base.sl_pts, [0, 60, 80, 100, 120, 150, 200, 1e9])
    print(base.groupby(b, observed=True).net.agg(n="size", win=lambda x: round(100 * (x > 0).mean(), 1),
                                                 avg="mean", PF=lambda x: round(R.pf(x), 2), net="sum").round(1).to_string())
    rows = [{"rule": "current (no skip)", **summ(base, sessions)}]
    for n in (20, 50, 100):
        rows.append({"rule": f"skip if SL > avg of last {n} losses", **summ(pick(c, "rolling", n), sessions)})
    for p in (80, 100, 120, 150, 180, 220):
        rows.append({"rule": f"skip if SL > {p} pts (fixed)", **summ(pick(c, "fixed", p), sessions)})
    print("\n" + pd.DataFrame(rows).to_string(index=False))

"""Cut the average loss of the "new" rule, keep the average win (2026-12-01).

Base "new" (compare_pf.py): BANKNIFTY 1m, box 0.12% (1.08..2 ATR tall), VIX > 13,
bar >= 1.5 ATR, day position >= 0.5, entries to 12:30, stop 2R, lock +0.75R ->
+0.25R, time stop at bar 30 if best < +0.1R. Cost 10 pts.

Only the exit of a trade that has NOT yet locked is changed, so locked winners
keep their exit:
    fail   : close back inside the box (1), below the box middle (2), or below
             entry - 0.5R (3) -> exit at that close; only while not locked,
             only within the first fail_bars bars (0 = any time)
    tighten: after tight_bars bars, if not locked, stop -> entry - tight_r x R
    cap    : the stop is never more than cap_atr x ATR from entry
    tstop  : exit at bar tsb if best < tsm x R

Run: uv run python backtesting/bnf_cluster_1m/research_loss.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numba import njit, prange

import check_win50 as C
import research as R

COST = 10.0


@njit(parallel=True, cache=True)
def simulate(ci, cd, cbh, cbl, day, mins, o, h, l, c, atr, ex, square_off, max_risk_atr):  # noqa: E741
    """ex[k] = (sm, la, lt, tsb, tsm, fail_mode, fail_bars, tight_bars, tight_r, cap_atr)."""
    m = len(ci)
    ne = ex.shape[0]
    gross = np.full((ne, m), np.nan)
    xbar = np.full((ne, m), -1, np.int64)
    for j in prange(m):
        i = ci[j]
        e = i + 1
        d = cd[j]
        entry = o[e]
        cap = max_risk_atr * atr[i]
        if d == 1:
            s0 = max(cbl[j], entry - cap)
            if entry <= s0:
                continue
        else:
            s0 = min(cbh[j], entry + cap)
            if entry >= s0:
                continue
        r0 = abs(entry - s0)
        edge = cbh[j] if d == 1 else cbl[j]
        mid = 0.5 * (cbh[j] + cbl[j])
        for k in range(ne):
            sm, la, lt, tsb, tsm = ex[k, 0], ex[k, 1], ex[k, 2], ex[k, 3], ex[k, 4]
            fm, fb, tb, tr, ca = ex[k, 5], ex[k, 6], ex[k, 7], ex[k, 8], ex[k, 9]
            dist = sm * r0
            if ca > 0:
                dist = min(dist, ca * atr[i])
            stop = entry - d * dist
            best = entry
            locked = False
            q = e
            px = np.nan
            while True:
                if q >= len(c) or day[q] != day[e] or mins[q] >= square_off:
                    q -= 1
                    px = c[q]
                    break
                if (l[q] <= stop) if d == 1 else (h[q] >= stop):
                    px = stop
                    break
                if d == 1:
                    best = max(best, h[q])
                    mfe = best - entry
                else:
                    best = min(best, l[q])
                    mfe = entry - best
                if la > 0 and mfe >= la * r0:
                    lvl = entry + d * lt * r0
                    stop = max(stop, lvl) if d == 1 else min(stop, lvl)
                    locked = True
                n = q - e + 1
                if not locked:
                    if fm > 0 and (fb == 0 or n <= fb):
                        if fm == 1:
                            lvl = edge
                        elif fm == 2:
                            lvl = mid
                        else:
                            lvl = entry - d * 0.5 * r0
                        if (c[q] < lvl) if d == 1 else (c[q] > lvl):
                            px = c[q]
                            break
                    if tb > 0 and n >= tb:
                        lvl = entry - d * tr * r0
                        stop = max(stop, lvl) if d == 1 else min(stop, lvl)
                if tsb > 0 and n == tsb and mfe < tsm * r0:
                    px = c[q]
                    break
                q += 1
            gross[k, j] = (px - entry) * d
            xbar[k, j] = q
    return gross, xbar


def stats(net, dates):
    oos = dates >= R.OOS_FROM
    y26 = dates >= pd.Timestamp("2026-01-01").date()
    out = {}
    for nm, msk in (("all", np.ones(len(net), bool)), ("is", ~oos), ("oos", oos), ("26", y26)):
        x = net[msk]
        out[f"{nm}_PF"] = R.pf(x)
        if nm == "all":
            out["n"] = len(x)
            out["win%"] = 100 * (x > 0).mean()
            out["avg_win"] = x[x > 0].mean()
            out["avg_loss"] = x[x <= 0].mean()
            out["net"] = x.sum()
        if nm in ("is", "oos"):
            out[f"{nm}_win"] = 100 * (x > 0).mean()
            out[f"{nm}_loss"] = x[x <= 0].mean()
    return out


def name(e):
    sm, la, lt, tsb, tsm, fm, fb, tb, tr, ca = e
    s = [f"stop {sm}R"]
    if tsb:
        s.append(f"tstop {int(tsb)}b<{tsm}R")
    if fm:
        s.append({1: "fail:in box", 2: "fail:<box mid", 3: "fail:<-0.5R"}[int(fm)] + (f" {int(fb)}b" if fb else ""))
    if tb:
        s.append(f"tighten {tr}R @{int(tb)}b")
    if ca:
        s.append(f"cap {ca}ATR")
    return ", ".join(s)


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    B = C.setup()
    P = C.PICK
    t = C.cands(B, P["box"])
    keep = ((t["wick"] <= P["wick"]) & (t["bar_atr"] >= P["bar_atr"]) & (t["daypos"] >= P["daypos"])
            & (t["box_atr"] <= P["box_atr"]) & (t["box_atr"] >= 1.08) & (t["vix"] > P["vix"]))
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in t.items()}
    exits = []
    for (sm, ca), (tsb, tsm), (fm, fb), (tb, tr) in itertools.product(
        ((2.0, 0), (2.0, 3.0), (2.0, 4.0), (2.0, 5.0), (1.5, 0)),
        ((30, 0.1), (20, 0.1), (15, 0.1), (20, 0.25), (0, 0.0)),
        ((0, 0), (1, 0), (1, 3), (1, 5), (1, 10), (2, 0), (2, 5), (2, 10), (3, 0), (3, 10)),
        ((0, 0.0), (10, 1.0), (10, 1.5), (20, 1.0), (20, 1.5)),
    ):
        exits.append((sm, 0.75, 0.25, tsb, tsm, fm, fb, tb, tr, ca))
    EX = np.array(exits, float)
    g, xb = simulate(sub["ci"], sub["cd"], sub["cbh"], sub["cbl"], B["day"], B["mins"], B["o"], B["h"], B["l"],
                     B["c"], B["atr"], EX, R.SQUARE_OFF, R.MAX_RISK_ATR)
    cday, emin = B["day"][sub["ci"]], B["mins"][sub["ci"] + 1]
    dates = B["days"][cday]
    allk = np.ones(len(sub["ci"]), bool)
    rows = []
    for k in range(len(EX)):
        take = R.select(sub["ci"], sub["cs"], cday, emin, allk, xb[k], 2, P["entry_to"])
        rows.append({"exit": name(EX[k]), "k": k, **stats(g[k][take] - COST, dates[take])})
    df = pd.DataFrame(rows)
    df.to_parquet(R.OUT / "search_loss.parquet")
    base = df[df.exit == "stop 2.0R, tstop 30b<0.1R"].iloc[0]
    print("BASE (new):\n" + df[df.exit == base.exit].drop(columns="k").round(2).to_string(index=False))
    ok = df[(df.avg_win >= base.avg_win - 3) & (df.avg_loss > base.avg_loss + 10) & (df["win%"] >= 60)
            & (df.is_PF >= base.is_PF) & (df.oos_PF >= base.oos_PF)]
    print(f"\n{len(ok)} exits: avg win within 3 pts of base, avg loss >= 10 pts smaller, win >= 60%,"
          " PF >= base in BOTH periods. Top 25 by avg loss:")
    print(ok.sort_values("avg_loss", ascending=False).drop(columns="k").head(25).round(2).to_string(index=False))
    print("\nTop 15 by min(IS, OOS) PF among them:")
    ok = ok.assign(minPF=ok[["is_PF", "oos_PF"]].min(axis=1))
    print(ok.sort_values("minPF", ascending=False).drop(columns="k").head(15).round(2).to_string(index=False))

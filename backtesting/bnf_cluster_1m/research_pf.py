"""Raise PF of the 1m pick (check_win50.PICK) without lowering its win rate.

User (2026-12-01): "improve the pf keeping the win rate unchanged".
Base: BANKNIFTY 1m, box 0.12%, VIX > 13, bar >= 1.5 ATR, day position >= 0.5,
box <= 2 ATR, entries to 12:30, stop 1.5R, lock +0.75R -> +0.25R. Cost 10 pts.

Two levers, chosen on IS 2020-10..2023-12, checked on OOS 2024..2026-11:
  1. extra entry filters (one feature threshold at a time, then pairs)
  2. a time stop: if after N bars the best move is still below x R, exit at
     that bar's close (cuts trades that go nowhere before they reach the full stop)
  3. a trail after the lock: from +A R the stop follows the best price D R
     behind, so a locked winner keeps more of a big move (win count unchanged)

Run: uv run python backtesting/bnf_cluster_1m/research_pf.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numba import njit, prange

import check_win50 as C
import research as R

COST = 10.0
MIN_WIN = 63.0  # base pick wins 63.3% at 10 pts; keep at least that
MIN_WK = 3.0


@njit(parallel=True, cache=True)
def simulate(ci, cd, cbh, cbl, day, mins, o, h, l, c, atr, ex, square_off, max_risk_atr):  # noqa: E741
    """ex[k] = (stop_mult, lock_at, lock_to, ts_bars, ts_mfe_r, trail_from_r, trail_dist_r)."""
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
        for k in range(ne):
            sm, la, lt, tsb, tsm = ex[k, 0], ex[k, 1], ex[k, 2], ex[k, 3], ex[k, 4]
            tf, td = ex[k, 5], ex[k, 6]
            stop = entry - d * sm * r0
            best = entry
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
                if tf > 0 and mfe >= tf * r0:
                    lvl = best - d * td * r0
                    stop = max(stop, lvl) if d == 1 else min(stop, lvl)
                if tsb > 0 and q - e + 1 == tsb and mfe < tsm * r0:
                    px = c[q]
                    break
                q += 1
            gross[k, j] = (px - entry) * d
            xbar[k, j] = q
    return gross, xbar


def features(B, t):
    ci, cd = t["ci"], t["cd"]
    idx = B["idx"]
    df = pd.DataFrame({"o": B["o"], "c": B["c"], "day": B["day"]})
    day_open = df.groupby("day").o.transform("first").to_numpy()
    last_close = df.groupby("day").c.last()
    prev_close = last_close.shift(1).reindex(df.day).to_numpy()
    ema50 = pd.Series(B["c"]).ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = pd.Series(B["c"]).ewm(span=200, adjust=False).mean().to_numpy()
    c = B["c"][ci]
    atr = B["atr"][ci]
    edge = np.where(cd == 1, t["cbh"], t["cbl"])
    # daily range so far vs a 14-day average daily range
    dhi = df.assign(h=B["h"]).groupby("day").h.cummax().to_numpy()
    dlo = df.assign(l=B["l"]).groupby("day").l.cummin().to_numpy()
    drange = pd.Series(B["h"]).groupby(B["day"]).max() - pd.Series(B["l"]).groupby(B["day"]).min()
    adr = drange.rolling(14).mean().shift(1).reindex(B["day"]).to_numpy()
    f = {
        "minute": B["mins"][ci + 1],
        "ext_atr": (c - edge) * cd / atr,                       # close beyond the box, in ATR
        "len": ci - t["cs"],                                    # cluster length, bars
        "open_side": (c - day_open[ci]) * cd / atr,             # with today's move from the open
        "pc_side": (c - prev_close[ci]) * cd / atr,             # with the move from yesterday's close
        "ema50_side": (c - ema50[ci]) * cd / atr,
        "ema200_side": (c - ema200[ci]) * cd / atr,
        "ema50_slope": (ema50[ci] - ema50[ci - 10]) * cd / atr,
        "range_used": (dhi[ci] - dlo[ci]) / adr[ci],            # today's range so far / ADR14
        "vix_hi": -t["vix"],                                    # upper VIX cap as ">= -cap"
        "box_atr_lo": t["box_atr"],                             # minimum box height
        "bar_atr": t["bar_atr"],
        "atr_pct": atr / c * 100,
    }
    return {k: np.nan_to_num(v.astype(float), nan=-1e9) for k, v in f.items()}


def run_sel(B, t, keep, g, xb, entry_to):
    cday, emin = B["day"][t["ci"]], B["mins"][t["ci"] + 1]
    take = R.select(t["ci"], t["cs"], cday, emin, keep, xb, 2, entry_to)
    return take


def score(net, dates, is_days, oos_days):
    oos = dates >= R.OOS_FROM
    y26 = dates >= pd.Timestamp("2026-01-01").date()
    out = {}
    for name, m, nd in (("is", ~oos, is_days), ("oos", oos, oos_days)):
        x = net[m]
        out[f"{name}_wk"] = len(x) / (nd / 5)
        out[f"{name}_win"] = 100 * (x > 0).mean() if len(x) else np.nan
        out[f"{name}_PF"] = R.pf(x) if len(x) else np.nan
    x = net[y26]
    out["y26_n"] = len(x)
    out["y26_win"] = 100 * (x > 0).mean() if len(x) else np.nan
    out["y26_PF"] = R.pf(x) if len(x) else np.nan
    out["all_PF"] = R.pf(net)
    out["all_win"] = 100 * (net > 0).mean()
    out["net"] = net.sum()
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    B = C.setup()
    P = C.PICK
    t = C.cands(B, P["box"])
    F = features(B, t)
    base_keep = ((t["wick"] <= P["wick"]) & (t["bar_atr"] >= P["bar_atr"]) & (t["daypos"] >= P["daypos"])
                 & (t["box_atr"] <= P["box_atr"]) & (t["vix"] > P["vix"]))
    exits = [(1.5, 0.75, 0.25, 0, 0.0, 0.0, 0.0)]
    for sm, (tsb, tsm), (tf, td) in itertools.product(
        (1.5, 2.0), ((0, 0.0), (15, 0.1), (30, 0.1)),
        ((0.0, 0.0), (1.0, 0.5), (1.5, 0.75), (1.5, 1.0), (2.0, 1.0), (2.0, 1.5), (3.0, 1.0), (3.0, 1.5), (3.0, 2.0), (4.0, 2.0)),
    ):
        exits.append((sm, 0.75, 0.25, tsb, tsm, tf, td))
    EX = np.array(exits, float)
    g, xb = simulate(t["ci"], t["cd"], t["cbh"], t["cbl"], B["day"], B["mins"], B["o"], B["h"], B["l"],
                     B["c"], B["atr"], EX, R.SQUARE_OFF, R.MAX_RISK_ATR)
    dates_all = B["days"][B["day"][t["ci"]]]
    is_days = sum(1 for d in B["days"] if d < R.OOS_FROM)
    oos_days = len(B["days"]) - is_days

    def evaluate(keep, k, entry_to=P["entry_to"]):
        take = run_sel(B, t, keep, g[k], xb[k], entry_to)
        return score(g[k][take] - COST, dates_all[take], is_days, oos_days)

    def ename(k):
        sm, la, lt, tsb, tsm, tf, td = EX[k]
        s = f"stop {sm}R"
        if tsb:
            s += f", tstop {int(tsb)}b<{tsm}R"
        if tf:
            s += f", trail {td}R from +{tf}R"
        return s

    # 1) exits alone
    rows = [{"variant": ename(k), **evaluate(base_keep, k)} for k in range(len(EX))]
    ex_df = pd.DataFrame(rows)
    print("BASE:\n" + ex_df.head(1).round(2).to_string(index=False))
    print("\n== exit variants (base filters), top by IS PF with win and frequency kept")
    ok = ex_df[(ex_df.is_win >= MIN_WIN) & (ex_df.oos_win >= MIN_WIN) & (ex_df.is_wk >= MIN_WK)]
    ex_df.to_parquet(R.OUT / "search_pf_exits.parquet")
    print(ok.sort_values("is_PF", ascending=False).head(25).round(2).to_string(index=False))

    # 2) single feature filters, with the base exit and the best IS exit
    best_k = int(ok.sort_values("is_PF", ascending=False).index[0]) if len(ok) else 0
    rows = []
    for name, v in F.items():
        qs = np.unique(np.nanquantile(v[base_keep & (v > -1e8)], [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]))
        for th in qs:
            keep = base_keep & (v >= th)
            for k in {0, best_k}:
                rows.append({"filter": f"{name} >= {th:.3g}", "exit": ename(k), "feat": name, "th": th, "k": k,
                             **evaluate(keep, k)})
    for et in (11 * 60, 11 * 60 + 30, 12 * 60):
        for k in {0, best_k}:
            rows.append({"filter": f"entry_to {et // 60}:{et % 60:02d}", "exit": ename(k), "feat": "entry_to",
                         "th": et, "k": k, **evaluate(base_keep, k, et)})
    fd = pd.DataFrame(rows)
    fd.to_parquet(R.OUT / "search_pf_single.parquet")
    okf = fd[(fd.is_win >= MIN_WIN) & (fd.oos_win >= MIN_WIN) & (fd.is_wk >= MIN_WK) & (fd.oos_wk >= MIN_WK)]
    print("\n== single filters, top 25 by IS PF (win >= 63 and >= 3/wk in both periods)")
    print(okf.sort_values("is_PF", ascending=False).drop(columns=["feat", "th", "k"]).head(25).round(2).to_string(index=False))

    # 3) pairs of the 8 best single filters (by IS PF), any exit among {0, best_k}
    top = okf.sort_values("is_PF", ascending=False).drop_duplicates("feat").head(8)
    rows = []
    for (_, a), (_, b) in itertools.combinations(top.iterrows(), 2):
        keep = base_keep & (F[a.feat] >= a.th) & (F[b.feat] >= b.th)
        for k in {0, best_k}:
            rows.append({"filter": f"{a['filter']} & {b['filter']}", "exit": ename(k), **evaluate(keep, k)})
    pdf = pd.DataFrame(rows)
    okp = pdf[(pdf.is_win >= MIN_WIN) & (pdf.oos_win >= MIN_WIN) & (pdf.is_wk >= MIN_WK) & (pdf.oos_wk >= MIN_WK)]
    print("\n== filter pairs, top 15 by IS PF")
    print(okp.sort_values("is_PF", ascending=False).head(15).round(2).to_string(index=False))

"""BANKNIFTY 1m cluster breakout - win rate > 50% and >= 3 trades a week.

User target (2026-12-01): BANKNIFTY, 1-minute candles, win rate above 50%,
at least 3 trades a week, box 0.05-0.15% of price.

Candidates come from research.py (same cluster walk as the live SENSEX scan()).
Exits here are built for hit rate instead of runners:
    stop    : entry -/+ stop_mult x initial risk (initial risk = entry to box
              edge, capped at 2.5 ATR)
    target  : target_r x initial risk (0 = none)
    lock    : once the best move reaches lock_at x risk, the stop is never
              worse than entry + lock_to x risk
    max_bars: exit at the close after this many bars (0 = none)
    always  : square-off 15:00
Filters as research.py plus EMA alignment (long only above EMA(ema) of 1m
closes, short only below).

Win = net > 0 after cost. Rules chosen on IS 2020-10..2023-12, checked on
OOS 2024-01..2026-11.

Run: uv run python backtesting/bnf_cluster_1m/research_win50.py [cost_pts, default 5]
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numba import njit, prange

import research as R

import sys

COST = float(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 5.0
STOP_MULT = (0.75, 1.0, 1.5)
TARGET_R = (0.0, 0.5, 0.75, 1.0, 1.5)
LOCKS = ((0.0, 0.0), (0.5, 0.1), (0.75, 0.25), (0.75, 0.4), (1.0, 0.4), (1.0, 0.5), (1.25, 0.6))
MAX_BARS = (0, 15, 30)
EXITS = np.array(list(itertools.product(STOP_MULT, TARGET_R, LOCKS, MAX_BARS)), dtype=object)
EX = np.array([[s, t, la, lt, mb] for s, t, (la, lt), mb in EXITS], float)

GRID = {
    "vix": (0.0, 13.0),
    "wick": (0.0, 0.2, 1.01),
    "bar_atr": (0.0, 0.75, 1.5),
    "daypos": (0.0, 0.5, 0.7),
    "box_atr": (99.0, 2.0),
    "ema": (0, 20, 50),
    "entry_to": (12 * 60 + 30, 14 * 60 + 30),
}


@njit(parallel=True, cache=True)
def simulate(ci, cd, cbh, cbl, day, mins, o, h, l, c, atr, ex, square_off, max_risk_atr):  # noqa: E741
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
            sm, tr, la, lt, mb = ex[k, 0], ex[k, 1], ex[k, 2], ex[k, 3], ex[k, 4]
            r = sm * r0
            stop = entry - d * r
            tgt = entry + d * tr * r0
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
                if tr > 0 and ((h[q] >= tgt) if d == 1 else (l[q] <= tgt)):
                    px = tgt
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
                if mb > 0 and q - e + 1 >= mb:
                    px = c[q]
                    break
                q += 1
            gross[k, j] = (px - entry) * d
            xbar[k, j] = q
    return gross, xbar


@njit(cache=True)
def evaluate(ci, cs, cday, cmin, keep, xbar_k, gross_k, oos, entry_from, entry_to, cost):
    """Sequential pick, then (n, wins, gain, loss) for IS and OOS."""
    out = np.zeros((2, 4))
    last_exit = -1
    cur = -1
    taken = 0
    for j in range(len(ci)):
        if cday[j] != cur:
            cur = cday[j]
            taken = 0
        if not keep[j] or xbar_k[j] < 0 or cs[j] <= last_exit:
            continue
        if taken >= 2 or cmin[j] < entry_from or cmin[j] > entry_to:
            continue
        taken += 1
        last_exit = xbar_k[j]
        net = gross_k[j] - cost
        p = 1 if oos[j] else 0
        out[p, 0] += 1
        if net > 0:
            out[p, 1] += 1
            out[p, 2] += net
        else:
            out[p, 3] -= net
    return out


def exit_name(k):
    s, t, (la, lt), mb = EXITS[k]
    parts = [f"stop {s}R"]
    parts.append(f"tgt {t}R" if t else "no tgt")
    if la:
        parts.append(f"lock {la}->{lt}R")
    if mb:
        parts.append(f"{mb} bars")
    return ", ".join(parts)


if __name__ == "__main__":
    b1 = R.load_1m()
    v = pd.read_parquet(R.VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)
    B = R.bars_for(b1, 1, v)
    closes = pd.Series(B["c"])
    emas = {n: closes.ewm(span=n, adjust=False).mean().to_numpy() for n in (20, 50)}
    dates = B["days"]
    is_days = sum(1 for d in dates if d < R.OOS_FROM)
    is_wk, oos_wk = is_days / 5, (len(dates) - is_days) / 5
    rows = []
    for box in R.BOXES:
        ci, cd, cbh, cbl, cdp, cs = R.candidates(B["day"], B["h"], B["l"], B["c"], B["atr"], box, 4)
        g, xb = simulate(ci, cd, cbh, cbl, B["day"], B["mins"], B["o"], B["h"], B["l"], B["c"],
                         B["atr"], EX, R.SQUARE_OFF, R.MAX_RISK_ATR)
        h, l, c, atr = B["h"][ci], B["l"][ci], B["c"][ci], B["atr"][ci]  # noqa: E741
        rng = h - l
        wick = np.nan_to_num(np.where(cd == 1, h - c, c - l) / np.where(rng > 0, rng, np.nan), nan=1.0)
        f = {
            "wick": wick, "bar_atr": rng / atr, "daypos": cdp, "box_atr": (cbh - cbl) / atr,
            "vix": B["vix"][ci],
        }
        align = {0: np.ones(len(ci), bool)}
        for n, e in emas.items():
            align[n] = np.where(cd == 1, c > e[ci], c < e[ci])
        cday, emin = B["day"][ci], B["mins"][ci + 1]
        oos = B["days"][cday] >= R.OOS_FROM
        print(f"box {box * 100:.2f}%: {len(ci)} candidates, simulated", flush=True)
        for vx, wk, ba, dp, bx, em, et in itertools.product(*GRID.values()):
            keep = (
                (f["wick"] <= wk) & (f["bar_atr"] >= ba) & (f["daypos"] >= dp)
                & (f["box_atr"] <= bx) & align[em] & ((f["vix"] > vx) if vx else True)
            )
            for k in range(len(EX)):
                o = evaluate(ci, cs, cday, emin, keep, xb[k], g[k], oos, R.ENTRY_FROM, et, COST)
                rows.append((box * 100, k, vx, wk, ba, dp, bx, em, et, *o.ravel()))
    cols = ["box", "exit", "vix", "wick", "bar_atr", "daypos", "box_atr", "ema", "entry_to",
            "is_n", "is_w", "is_gain", "is_loss", "oos_n", "oos_w", "oos_gain", "oos_loss"]
    df = pd.DataFrame(rows, columns=cols)
    for p, wk in (("is", is_wk), ("oos", oos_wk)):
        df[f"{p}_wk"] = df[f"{p}_n"] / wk
        df[f"{p}_win"] = 100 * df[f"{p}_w"] / df[f"{p}_n"]
        df[f"{p}_PF"] = df[f"{p}_gain"] / df[f"{p}_loss"]
        df[f"{p}_net"] = df[f"{p}_gain"] - df[f"{p}_loss"]
    df["exit_name"] = [exit_name(int(k)) for k in df.exit]
    df.to_parquet(R.OUT / f"search_win50_cost{COST:g}.parquet")
    print(len(df), "configs")

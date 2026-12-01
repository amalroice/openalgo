"""BANKNIFTY cluster breakout - filter / timeframe search (research, 2026-12-01).

Follows backtest.py (the plain box-size sweep). Every breakout candidate is
found once per (timeframe, box size) with its features; every exit variant is
simulated once per candidate; then filter combinations select trades
sequentially (one position at a time, max 2 a day, a new signal only after the
previous exit bar). Numba keeps the ~30k-config grid to minutes.

Candidate (long; short mirrored): >= MIN_CANDLES bars in a box of height
<= box_pct x price, signal bar CLOSES above the box, entry next bar open,
stop = box low tightened to 2.5 ATR(14). The box height is checked on every
bar, as the live SENSEX scan() does; a signal is taken only if its cluster
began after the previous exit bar (live restarts the walk there).

Features per candidate: wick (breakout-side wick / bar range; 0 = zero wick),
bar_atr (signal bar range / ATR), daypos (close location in today's range so
far, trade side), box_atr (box height / ATR), vix (India VIX, 5m, known at the
bar end), minute of entry.

Selection is done on IS = 2020-10..2023-12 and checked once on
OOS = 2024-01..2026-11.

Run: uv run python backtesting/bnf_cluster_1m/research.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "workspace/indicators/data/bnf1m/BANKNIFTY.parquet"
VIX = ROOT / "workspace/indicators/data/long2016/INDIAVIX_NSE_INDEX.parquet"
OUT = Path(__file__).resolve().parent

MIN_CANDLES = 4
MAX_RISK_ATR = 2.5
SQUARE_OFF = 15 * 60
ENTRY_FROM = 9 * 60 + 30
OOS_FROM = pd.Timestamp("2024-01-01").date()
TFS = (1, 3, 5)
BOXES = (0.0005, 0.0007, 0.0010, 0.0012, 0.0015)
# exit id -> (trail_dist, trail_step, target_R, lock_at_atr, lock_atr); dist/step < 0 = x box
EXITS = {
    0: ("sensex trail 0.5/0.2%", 0.005, 0.002, 0.0, 0.0, 0.0),
    1: ("trail 0.3/0.1%", 0.003, 0.001, 0.0, 0.0, 0.0),
    2: ("box trail 2x/1x", -2.0, -1.0, 0.0, 0.0, 0.0),
    3: ("sensex trail + lock 1.5->0.5 ATR", 0.005, 0.002, 0.0, 1.5, 0.5),
    4: ("2R target", 0.0, 0.0, 2.0, 0.0, 0.0),
}


def load_1m() -> pd.DataFrame:
    b = pd.read_parquet(DATA).sort_index()
    b = b[~b.index.duplicated(keep="last")]
    b = b[b.index.dayofweek < 5]
    m = b.index.hour * 60 + b.index.minute
    b = b[(m >= 9 * 60 + 15) & (m <= 15 * 60 + 29)][["open", "high", "low", "close"]]
    n = b.groupby(b.index.date).size()
    good = set(n[n >= 300].index)
    return b[pd.Index(b.index.date).isin(good)]


def bars_for(b1: pd.DataFrame, tf: int, vix: pd.Series) -> dict:
    if tf == 1:
        b = b1.copy()
    else:
        b = (
            b1.resample(f"{tf}min", origin="start_day", offset="15min")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
        )
    prev = b.close.shift(1)
    tr = pd.concat([b.high - b.low, (b.high - prev).abs(), (b.low - prev).abs()], axis=1).max(
        axis=1
    )
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    # VIX known at the END of the signal bar
    v = vix.reindex(b.index + pd.Timedelta(minutes=tf), method="ffill").to_numpy(float)
    dates = pd.Index(b.index.date)
    codes, uniq = pd.factorize(dates)
    return {
        "idx": b.index,
        "day": codes.astype(np.int64),
        "days": np.array(uniq),
        "mins": (b.index.hour * 60 + b.index.minute).to_numpy(np.int64),
        "dow": b.index.dayofweek.to_numpy(np.int64),
        "o": b.open.to_numpy(float),
        "h": b.high.to_numpy(float),
        "l": b.low.to_numpy(float),
        "c": b.close.to_numpy(float),
        "atr": atr.to_numpy(float),
        "vix": v,
        "tf": tf,
    }


@njit(cache=True)
def candidates(day, h, l, c, atr, box_pct, min_candles):  # noqa: E741
    """Signal bars of the cluster walk: (i, dir, box_hi, box_lo, daypos)."""
    n = len(c)
    out_i = np.empty(n, np.int64)
    out_d = np.empty(n, np.int64)
    out_bh = np.empty(n)
    out_bl = np.empty(n)
    out_dp = np.empty(n)
    out_s = np.empty(n, np.int64)
    k = 0
    start = 0
    dhi = h[0]
    dlo = l[0]
    for i in range(n):
        if i == 0 or day[i] != day[i - 1]:
            start = i
            dhi = h[i]
            dlo = l[i]
        else:
            dhi = max(dhi, h[i])
            dlo = min(dlo, l[i])
        if i - start >= min_candles and i + 1 < n and day[i + 1] == day[i]:
            bh = h[start:i].max()
            bl = l[start:i].min()
            d = 1 if c[i] > bh else (-1 if c[i] < bl else 0)
            if d != 0:
                rng = dhi - dlo
                pos = (c[i] - dlo) / rng if rng > 0 else 0.5
                out_i[k] = i
                out_d[k] = d
                out_bh[k] = bh
                out_bl[k] = bl
                out_dp[k] = pos if d == 1 else 1.0 - pos
                out_s[k] = start
                k += 1
        while start < i and h[start : i + 1].max() - l[start : i + 1].min() > box_pct * c[i]:
            start += 1
    return out_i[:k], out_d[:k], out_bh[:k], out_bl[:k], out_dp[:k], out_s[:k]


@njit(cache=True)
def simulate(ci, cd, cbh, cbl, day, mins, o, h, l, c, atr, box_pct, ex):  # noqa: E741
    """Exit every candidate under exits ex[k] = (dist, step, tgt_r, lock_at, lock).

    Returns gross[k, j], exit_bar[k, j], risk[j]."""
    m = len(ci)
    ne = ex.shape[0]
    gross = np.full((ne, m), np.nan)
    xbar = np.full((ne, m), -1, np.int64)
    risk = np.full(m, np.nan)
    for j in range(m):
        i = ci[j]
        e = i + 1
        d = cd[j]
        entry = o[e]
        cap = MAX_RISK_ATR * atr[i]
        if d == 1:
            stop0 = max(cbl[j], entry - cap)
            if entry <= stop0:
                continue
        else:
            stop0 = min(cbh[j], entry + cap)
            if entry >= stop0:
                continue
        r = abs(entry - stop0)
        risk[j] = r
        a = atr[i]
        for k in range(ne):
            dist, step, tgt_r, lock_at, lock = ex[k, 0], ex[k, 1], ex[k, 2], ex[k, 3], ex[k, 4]
            if dist < 0:
                dist = -dist * box_pct
                step = -step * box_pct
            stop = stop0
            tgt = entry + d * tgt_r * r if tgt_r > 0 else np.nan
            best = entry
            q = e
            px = np.nan
            while True:
                if q >= len(c) or day[q] != day[e] or mins[q] >= SQUARE_OFF:
                    q -= 1
                    px = c[q]
                    break
                if (l[q] <= stop) if d == 1 else (h[q] >= stop):
                    px = stop
                    break
                if tgt_r > 0 and ((h[q] >= tgt) if d == 1 else (l[q] <= tgt)):
                    px = tgt
                    break
                if d == 1:
                    best = max(best, h[q])
                    mfe = best - entry
                else:
                    best = min(best, l[q])
                    mfe = entry - best
                if dist > 0:
                    st = int(mfe // (step * entry))
                    if st >= 1:
                        lvl = entry + d * (st * step * entry - dist * entry)
                        stop = max(stop, lvl) if d == 1 else min(stop, lvl)
                if lock_at > 0 and mfe >= lock_at * a:
                    lvl = entry + d * lock * a
                    stop = max(stop, lvl) if d == 1 else min(stop, lvl)
                q += 1
            gross[k, j] = (px - entry) * d
            xbar[k, j] = q
    return gross, xbar, risk


@njit(cache=True)
def select(ci, cs, cday, cmin, keep, xbar_k, max_trades, entry_to):
    """Sequential pick: flat, max trades a day, entry window, filters in `keep`."""
    m = len(ci)
    take = np.zeros(m, np.bool_)
    last_exit = -1
    cur_day = -1
    taken = 0
    for j in range(m):
        if cday[j] != cur_day:
            cur_day = cday[j]
            taken = 0
        if not keep[j] or xbar_k[j] < 0:
            continue
        if cs[j] <= last_exit:  # live restarts the cluster on the bar after an exit
            continue
        if taken >= max_trades or cmin[j] < ENTRY_FROM or cmin[j] > entry_to:
            continue
        take[j] = True
        taken += 1
        last_exit = xbar_k[j]
    return take


def build(b1, vix):
    """Candidate tables for every (tf, box)."""
    out = {}
    for tf in TFS:
        B = bars_for(b1, tf, vix)
        ex = np.array([v[1:] for v in EXITS.values()], float)
        for box in BOXES:
            ci, cd, cbh, cbl, cdp, cs = candidates(B["day"], B["h"], B["l"], B["c"], B["atr"], box, MIN_CANDLES)
            g, xb, risk = simulate(
                ci, cd, cbh, cbl, B["day"], B["mins"], B["o"], B["h"], B["l"], B["c"], B["atr"], box, ex
            )
            h, l, c, atr = B["h"][ci], B["l"][ci], B["c"][ci], B["atr"][ci]  # noqa: E741
            rng = h - l
            wick = np.where(cd == 1, h - c, c - l) / np.where(rng > 0, rng, np.nan)
            out[(tf, box)] = {
                "i": ci,
                "start": cs,
                "dir": cd,
                "day": B["day"][ci],
                "date": B["days"][B["day"][ci]],
                "emin": B["mins"][ci + 1],
                "dow": B["dow"][ci],
                "wick": np.nan_to_num(wick, nan=1.0),
                "bar_atr": rng / atr,
                "box_atr": (cbh - cbl) / atr,
                "daypos": cdp,
                "vix": B["vix"][ci],
                "risk": risk,
                "gross": g,
                "xbar": xb,
                "entry_time": B["idx"][ci + 1],
            }
            print(f"tf {tf}m box {box * 100:.2f}%: {len(ci)} candidates", flush=True)
    return out


def pf(x):
    loss = -x[x <= 0].sum()
    return x[x > 0].sum() / loss if loss > 0 else np.inf


def summarize(net, dates, weeks):
    if len(net) == 0:
        return {}
    curve = np.cumsum(net)
    return {
        "n": len(net),
        "wk": len(net) / weeks,
        "win": 100 * (net > 0).mean(),
        "PF": pf(net),
        "avg": net.mean(),
        "net": net.sum(),
        "dd": float((curve - np.maximum.accumulate(curve)).min()),
    }


GRID = {
    "vix": (0.0, 13.0),
    "wick": (0.0, 0.1, 0.2, 0.35, 1.01),
    "bar_atr": (0.0, 0.5, 0.75, 1.0, 1.5),
    "daypos": (0.0, 0.5, 0.7),
    "box_atr": (99.0, 3.0, 2.0),
    "entry_to": (12 * 60 + 30, 14 * 60 + 30),
}


def search(cands, cost=10.0):
    rows = []
    all_dates = sorted({d for t in cands.values() for d in t["date"]})
    is_wk = sum(1 for d in all_dates if d < OOS_FROM) / 5
    oos_wk = sum(1 for d in all_dates if d >= OOS_FROM) / 5
    for (tf, box), t in cands.items():
        oos = t["date"] >= OOS_FROM
        for ek, ename in ((k, v[0]) for k, v in EXITS.items()):
            net_all = t["gross"][ek] - cost
            for vx, wk, ba, dp, bx, et in itertools.product(*GRID.values()):
                keep = (
                    (t["wick"] <= wk)
                    & (t["bar_atr"] >= ba)
                    & (t["daypos"] >= dp)
                    & (t["box_atr"] <= bx)
                    & ((t["vix"] > vx) if vx else True)
                )
                take = select(t["i"], t["start"], t["day"], t["emin"], keep, t["xbar"][ek], 2, et)
                a = summarize(net_all[take & ~oos], None, is_wk)
                b = summarize(net_all[take & oos], None, oos_wk)
                if not a or not b:
                    continue
                rows.append(
                    {
                        "tf": tf, "box": box * 100, "exit": ename, "vix": vx, "wick": wk,
                        "bar_atr": ba, "daypos": dp, "box_atr": bx, "entry_to": et,
                        **{f"is_{k}": v for k, v in a.items()},
                        **{f"oos_{k}": v for k, v in b.items()},
                    }
                )
        print(f"searched tf {tf} box {box}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b1 = load_1m()
    v = pd.read_parquet(VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)
    cands = build(b1, v)
    pd.to_pickle(cands, OUT / "cands.pkl")
    res = search(cands)
    res.to_parquet(OUT / "search.parquet")
    print(len(res), "configs")

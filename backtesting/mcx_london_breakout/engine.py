"""Indian-session support/resistance, London-session breakout research engine (MCX futures).

Levels come from the Indian session (09:00 IST to the range end). Breakouts are traded
from the range end until the entry cut-off; trades exit at stop, target or a fixed time.
All session times are DST-aware (London 08:00 / 16:30, COMEX 08:20 ET, shown in IST).

Event generation is grouped by (tf, range_end, entry_end, levels, entry mode); for each
event every (stop, target, exit time) outcome is simulated on 1m bars, so filter and
exit combinations are evaluated afterwards by masking (see search.py).

Fill rules: close-break entry fills at the open of the first 1m bar after the breakout
candle closes. Retest entry is a limit at the level, valid for RETEST_BARS candles, filled
at min(open, level) for longs. If stop and target fall in the same 1m bar the stop counts.
Cost COST_PCT of the entry price per round trip is subtracted.
"""

from __future__ import annotations

import os
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numba as nb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
READY = REPO / "workspace/indicators/data/mcx/ready"
IST = ZoneInfo("Asia/Kolkata")
LON = ZoneInfo("Europe/London")
NYC = ZoneInfo("America/New_York")

COST_PCT = 0.00025
MIN_STOP_PCT = 0.0004
RETEST_BARS = 5

TFS = [1, 2, 3, 5, 10, 15]
# session sets can be overridden by env (US-session runs): comma lists of day-dict keys
RANGE_ENDS = os.environ.get("MCX_RANGES", "LON,1530").split(",")
ENTRY_ENDS = os.environ.get("MCX_ENTRY_ENDS", "COMEX,LONC").split(",")
LEVELS = ["IR", "SW", "PD"]
ENTRIES = ["CL", "RT"]
STOPS = ["BC", "A05", "A10", "A15", "A20"]
TARGETS = [0.5, 0.75, 1.0, 1.5, 2.0, np.inf]
EXITS = os.environ.get("MCX_EXITS", "LONC,2315").split(",")
TAG = os.environ.get("MCX_TAG", "")
OUT_COLS = [f"{s}|{t}|{x}" for s in STOPS for t in TARGETS for x in EXITS]


def ist_min(day, hh, mm, tz) -> int:
    """Minutes after 09:00 IST of local time hh:mm in tz on that date."""
    t = datetime.combine(day, time(hh, mm), tzinfo=tz).astimezone(IST)
    return (t.hour - 9) * 60 + t.minute


def load_days(name: str = "GOLD") -> tuple[list[dict], pd.DataFrame]:
    d = pd.read_parquet(READY / f"{name}_1m.parquet")
    d = d[d["keep"]]
    mins = (d.index.hour - 9) * 60 + d.index.minute
    d = d.assign(m=mins)
    d = d[(d["m"] >= 0)]
    days = []
    for day, g in d.groupby(d.index.date):
        if len(g) < 300 or g["m"].iloc[0] > 60:  # skip evening-only holiday sessions
            continue
        days.append({
            "day": day, "seg": int(g["seg"].iloc[0]), "m": g["m"].to_numpy(np.int64),
            "o": g["open"].to_numpy(float), "h": g["high"].to_numpy(float),
            "l": g["low"].to_numpy(float), "c": g["close"].to_numpy(float),
            "v": g["volume"].to_numpy(float),
            "LON": ist_min(day, 8, 0, LON), "LONC": ist_min(day, 16, 30, LON),
            "COMEX": ist_min(day, 8, 20, NYC), "1530": 390, "2315": 855,
            "NY10": ist_min(day, 10, 0, NYC), "NY11": ist_min(day, 11, 0, NYC),
            "NY12": ist_min(day, 12, 0, NYC),
            **{f"ORB{n}": ist_min(day, 8, 20, NYC) + n for n in (15, 30, 60)},
        })
    # daily context from PREVIOUS kept days, roll jumps removed (zero return across a seg change)
    rows = []
    for x in days:
        rows.append({"day": x["day"], "seg": x["seg"], "o": x["o"][0], "h": x["h"].max(),
                     "l": x["l"].min(), "c": x["c"][-1]})
    dd = pd.DataFrame(rows).set_index("day")
    same = dd["seg"].eq(dd["seg"].shift())
    ret = (dd["c"] / dd["c"].shift() - 1).where(same, 0.0).fillna(0.0)
    adj = (1 + ret).cumprod()
    pc = dd["c"].shift().where(same)
    tr = pd.concat([dd["h"], pc], axis=1).max(axis=1) - pd.concat([dd["l"], pc], axis=1).min(axis=1)
    atrp = (tr / dd["c"]).rolling(14, min_periods=10).mean()
    ctx = pd.DataFrame({
        "trend20": np.sign(adj - adj.rolling(20, min_periods=15).mean()).shift(),
        "trend5": np.sign(adj - adj.shift(5)).shift(),
        "pd_dir": np.sign(dd["c"] - dd["o"]).shift(),
        "atrp": atrp.shift(),
        "pdh": dd["h"].shift().where(same), "pdl": dd["l"].shift().where(same),
    })
    return days, ctx


def tf_bars(x: dict, tf: int):
    b = x["m"] // tf
    ub, start = np.unique(b, return_index=True)
    end_idx = np.r_[start[1:], len(b)]
    o = x["o"][start]
    h = np.maximum.reduceat(x["h"], start)
    lo = np.minimum.reduceat(x["l"], start)
    c = x["c"][end_idx - 1]
    v = np.add.reduceat(x["v"], start)
    return ub * tf, (ub + 1) * tf, o, h, lo, c, v, end_idx


def wilder(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    out[n - 1] = a[:n].mean()
    for i in range(n, len(a)):
        out[i] = out[i - 1] + (a[i] - out[i - 1]) / n
    return out


def rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.clip(d, 0, None), n), wilder(np.clip(-d, 0, None), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + up / dn)


def ema(c: np.ndarray, n: int) -> np.ndarray:
    out = np.empty(len(c))
    k = 2 / (n + 1)
    out[0] = c[0]
    for i in range(1, len(c)):
        out[i] = out[i - 1] + k * (c[i] - out[i - 1])
    return out


@nb.njit(cache=True)
def simulate(h, lo, ent_i, entry, side, stops, targets, exit_idx, cost):
    """pnl in price points for each (stop, target, exit) combination, flattened."""
    ns, nt, nx = len(stops), len(targets), len(exit_idx)
    out = np.empty(ns * nt * nx)
    k = 0
    for si in range(ns):
        d = stops[si]
        sp = entry - side * d
        for ti in range(nt):
            tg = entry + side * targets[ti] * d
            for xi in range(nx):
                last = exit_idx[xi]
                res = np.nan
                for j in range(ent_i, last):
                    hit_s = lo[j] <= sp if side > 0 else h[j] >= sp
                    if hit_s:
                        res = -d
                        break
                    hit_t = h[j] >= tg if side > 0 else lo[j] <= tg
                    if hit_t:
                        res = targets[ti] * d
                        break
                if np.isnan(res):
                    res = np.nan  # filled by caller with time-exit price
                out[k] = res
                k += 1
    return out


def time_exit_fill(out, c, last_idx_list, entry, side):
    """Replace NaN (no stop/target) with the close of the bar before each exit time."""
    nx = len(last_idx_list)
    for k in range(len(out)):
        if np.isnan(out[k]):
            li = last_idx_list[k % nx]
            out[k] = side * (c[max(li - 1, 0)] - entry)
    return out


def gen_events(days, ctx, tf, rng_end, ent_end, levels, entry_mode) -> tuple[pd.DataFrame, np.ndarray]:
    ev, outs = [], []
    targets = np.array(TARGETS, float)
    for x in days:
        re, ee = x[rng_end], x[ent_end]
        if ee <= re:
            continue
        s0, s1, o, h, lo, c, v, eidx = tf_bars(x, tf)
        rmask = s1 <= re
        if rmask.sum() < 5:
            continue
        ir = np.where(rmask)[0]
        ih, il = h[ir].max(), lo[ir].min()
        close_re = c[ir[-1]]
        res_lv, sup_lv = [ih], [il]
        cx = ctx.loc[x["day"]] if x["day"] in ctx.index else None
        if levels == "SW":
            k = 2
            for i in range(k, len(ir) - k):
                j = ir[i]
                if h[j] > h[j - k:j].max() and h[j] >= h[j + 1:j + k + 1].max():
                    if c[j + 1:ir[-1] + 1].max() <= h[j]:
                        res_lv.append(h[j])
                if lo[j] < lo[j - k:j].min() and lo[j] <= lo[j + 1:j + k + 1].min():
                    if c[j + 1:ir[-1] + 1].min() >= lo[j]:
                        sup_lv.append(lo[j])
        elif levels == "PD" and cx is not None and np.isfinite(cx["pdh"]):
            if cx["pdh"] > close_re:
                res_lv.append(cx["pdh"])
            if cx["pdl"] < close_re:
                sup_lv.append(cx["pdl"])
        res_lv = sorted({r for r in res_lv if r > close_re})
        sup_lv = sorted({s for s in sup_lv if s < close_re})
        atr = wilder(np.r_[h[0] - lo[0], np.maximum(h[1:], c[:-1]) - np.minimum(lo[1:], c[:-1])], 14)
        rs = rsi(c)
        em = ema(c, 20)
        pv = np.cumsum((h + lo + c) / 3 * v)
        cv = np.cumsum(v)
        m1 = x["m"]
        ex_idx = np.array([np.searchsorted(m1, x[e]) for e in EXITS], np.int64)
        for i in np.where((s0 >= re) & (s1 <= ee))[0]:
            for side in (1, -1):
                if side > 0:
                    br = [r for r in res_lv if c[i] > r]
                else:
                    br = [s for s in sup_lv if c[i] < s]
                if not br:
                    continue
                lvl = max(br) if side > 0 else min(br)
                if side > 0:
                    res_lv = [r for r in res_lv if r not in br]
                else:
                    sup_lv = [s for s in sup_lv if s not in br]
                a = atr[i]
                if not np.isfinite(a) or a <= 0:
                    continue
                ei = np.searchsorted(m1, s1[i])
                if ei >= len(m1):
                    continue
                if entry_mode == "CL":
                    fill_i, fill = ei, x["o"][ei]
                    chk_i = ei
                else:
                    lim_end = np.searchsorted(m1, min(s1[i] + RETEST_BARS * tf, ee))
                    fill_i = -1
                    for j in range(ei, lim_end):
                        if (side > 0 and x["l"][j] <= lvl) or (side < 0 and x["h"][j] >= lvl):
                            fill_i = j
                            break
                    if fill_i < 0:
                        continue
                    fill = min(x["o"][fill_i], lvl) if side > 0 else max(x["o"][fill_i], lvl)
                    chk_i = fill_i
                bc = (fill - lo[i]) if side > 0 else (h[i] - fill)
                floor = MIN_STOP_PCT * fill
                stops = np.array([bc if bc > 0 else 0.5 * a, 0.5 * a, a, 1.5 * a, 2 * a])
                stops = np.maximum(stops, floor)
                if any(ex <= chk_i for ex in ex_idx):
                    continue
                raw = simulate(x["h"], x["l"], chk_i, fill, side, stops, targets, ex_idx, 0.0)
                raw = time_exit_fill(raw, x["c"], list(ex_idx), fill, side)
                cost = COST_PCT * fill
                pnl = raw - cost
                rr = pnl / fill * 100  # percent of entry price, after cost
                rng = c[i] - lo[i] if h[i] == lo[i] else h[i] - lo[i]
                body = abs(c[i] - o[i]) / rng if rng > 0 else 0
                cl = (c[i] - lo[i]) / rng if rng > 0 else 0.5
                vwap = pv[i] / cv[i] if cv[i] > 0 else c[i]
                vavg = v[max(0, i - 20):i].mean() if i > 0 else v[i]
                ev.append({
                    "day": x["day"], "t": s1[i], "side": side, "level": lvl, "entry": fill,
                    "f_trend20": (cx["trend20"] == side) if cx is not None else False,
                    "f_trend5": (cx["trend5"] == side) if cx is not None else False,
                    "f_pddir": (cx["pd_dir"] == side) if cx is not None else False,
                    "f_isdir": np.sign(close_re - x["o"][0]) == side,
                    "f_vwap": (c[i] - vwap) * side > 0,
                    "f_ema": (c[i] - em[i]) * side > 0,
                    "f_rsi": (rs[i] - 50) * side > 5,
                    "f_vol": v[i] > 1.5 * vavg,
                    "f_body": body >= 0.6,
                    "f_cloc": (cl >= 0.7) if side > 0 else (cl <= 0.3),
                    "f_narrow": cx is not None and np.isfinite(cx["atrp"]) and (ih - il) / close_re < 0.5 * cx["atrp"],
                    "f_wide": cx is not None and np.isfinite(cx["atrp"]) and (ih - il) / close_re >= 0.5 * cx["atrp"],
                    "f_noext": abs(c[i] - lvl) <= 0.5 * a,
                    "f_long": side > 0, "f_short": side < 0,
                })
                outs.append(rr)
    return pd.DataFrame(ev), (np.array(outs) if outs else np.empty((0, len(OUT_COLS))))

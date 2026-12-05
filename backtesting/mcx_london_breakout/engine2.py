"""Breakout engine v2: more confirmations, failed-breakout fade, silver cross-check.

Entry modes (signal = TF candle close beyond an Indian-session level, in the London window):
  CL  enter at the next 1m open after the breakout candle.
  RT  limit at the level after the break (retest), valid RETEST_BARS candles.
  RH  retest-and-hold: within RETEST_BARS candles a candle trades back to the level
      (within 0.1 ATR) and closes beyond it again; enter at the next 1m open.
  C2  two consecutive candle closes beyond the level; enter after the second.
  FB  failed breakout (fade): within RETEST_BARS candles a candle closes back inside the
      level; enter the OTHER way at the next 1m open. BC stop = beyond the breakout extreme.

Every event row carries `side` = direction of the TRADE, and all f_* alignment filters
are relative to the trade direction. Outcomes as in engine.py (percent of entry, after cost).
"""

from __future__ import annotations

import os

import engine as E
import numpy as np
import pandas as pd

ENTRIES2 = ["CL", "RT", "RH", "C2", "FB"]
# STRICT fills (set engine2.STRICT = True): a retest limit fills only when price trades
# TICK_PCT of price through the level, and on any fill bar only the stop can be hit
# (the bar's high/low may have come before the fill). Default off = original results.
STRICT = os.environ.get("MCX_STRICT") == "1"
TICK_PCT = 0.0002
THROUGH = os.environ.get("MCX_THROUGH", "1") == "1"     # STRICT: require the trade-through for a retest fill
CLOSE_RULE = os.environ.get("MCX_CLOSE_RULE") == "1"  # STRICT: on the fill bar a target also counts when the bar CLOSES beyond it


def silver_map(name: str = "SILVER") -> dict:
    days, _ = E.load_days(name)
    return {x["day"]: x for x in days}


def _ind(x, rng_end, tf):
    s0, s1, o, h, lo, c, v, _ = E.tf_bars(x, tf)
    rs = x["COMEX"] if rng_end.startswith("ORB") else 0
    r = (s0 >= rs) & (s1 <= x[rng_end])
    if r.sum() < 3:
        return None
    return h[r].max(), lo[r].min()


def gen_events2(days, ctx, sil, tf, rng_end, ent_end, levels, entry_mode):
    ev, outs = [], []
    targets = np.array(E.TARGETS, float)
    for x in days:
        re, ee = x[rng_end], x[ent_end]
        if ee <= re:
            continue
        s0, s1, o, h, lo, c, v, _ = E.tf_bars(x, tf)
        rs = x["COMEX"] if rng_end.startswith("ORB") else 0  # ORB: range from the COMEX open
        rmask = (s0 >= rs) & (s1 <= re)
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
                if h[j] > h[j - k:j].max() and h[j] >= h[j + 1:j + k + 1].max() and c[j + 1:ir[-1] + 1].max() <= h[j]:
                    res_lv.append(h[j])
                if lo[j] < lo[j - k:j].min() and lo[j] <= lo[j + 1:j + k + 1].min() and c[j + 1:ir[-1] + 1].min() >= lo[j]:
                    sup_lv.append(lo[j])
        elif levels == "PD" and cx is not None and np.isfinite(cx["pdh"]):
            if cx["pdh"] > close_re:
                res_lv.append(cx["pdh"])
            if cx["pdl"] < close_re:
                sup_lv.append(cx["pdl"])
        res_lv = sorted({r for r in res_lv if r > close_re})
        sup_lv = sorted({s for s in sup_lv if s < close_re})
        tr = np.r_[h[0] - lo[0], np.maximum(h[1:], c[:-1]) - np.minimum(lo[1:], c[:-1])]
        atr = E.wilder(tr, 14)
        rs = E.rsi(c)
        em = E.ema(c, 20)
        # ADX(14)
        up = np.r_[0, np.diff(h)]
        dn = np.r_[0, -np.diff(lo)]
        pdm = np.where((up > dn) & (up > 0), up, 0.0)
        ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pdi = 100 * E.wilder(pdm, 14) / atr
            ndi = 100 * E.wilder(ndm, 14) / atr
            dx = 100 * np.abs(pdi - ndi) / (pdi + ndi)
        adx = E.wilder(np.nan_to_num(dx), 14)
        pv = np.cumsum((h + lo + c) / 3 * v)
        cv = np.cumsum(v)
        m1 = x["m"]
        ex_idx = np.array([np.searchsorted(m1, x[e]) for e in E.EXITS], np.int64)
        sx = sil.get(x["day"]) if sil is not None else None
        sind = _ind(sx, rng_end, tf) if sx is not None else None
        isloc = (close_re - il) / (ih - il) if ih > il else 0.5
        gap = x["o"][0] - (cx["pdh"] + cx["pdl"]) / 2 if cx is not None and np.isfinite(cx["pdh"]) else 0.0
        win_bars = np.where((s0 >= re) & (s1 <= ee))[0]
        for i in win_bars:
            for bside in (1, -1):
                br = [r for r in res_lv if c[i] > r] if bside > 0 else [s for s in sup_lv if c[i] < s]
                if not br:
                    continue
                lvl = max(br) if bside > 0 else min(br)
                if bside > 0:
                    res_lv = [r for r in res_lv if r not in br]
                else:
                    sup_lv = [s for s in sup_lv if s not in br]
                a = atr[i]
                if not np.isfinite(a) or a <= 0:
                    continue
                # confirmation bar k (TF index) and trade side
                side, k = bside, i
                if entry_mode in ("RH", "C2", "FB"):
                    k = -1
                    last = min(len(c) - 1, i + E.RETEST_BARS)
                    for j in range(i + 1, last + 1):
                        if s1[j] > ee:
                            break
                        if entry_mode == "C2":
                            if (c[j] - lvl) * bside > 0:
                                k = j
                            break
                        if entry_mode == "FB":
                            if (c[j] - lvl) * bside < 0:
                                k, side = j, -bside
                                break
                        if entry_mode == "RH":
                            touched = (lo[j] <= lvl + 0.1 * a) if bside > 0 else (h[j] >= lvl - 0.1 * a)
                            if touched and (c[j] - lvl) * bside > 0:
                                k = j
                                break
                            if (c[j] - lvl) * bside < 0:
                                break
                    if k < 0:
                        continue
                ei = np.searchsorted(m1, s1[k])
                if ei >= len(m1):
                    continue
                if entry_mode == "RT":
                    lim_end = np.searchsorted(m1, min(s1[i] + E.RETEST_BARS * tf, ee))
                    fill_i = -1
                    for j in range(ei, lim_end):
                        thr = lvl * TICK_PCT if (STRICT and THROUGH) else 0.0
                        if (side > 0 and x["l"][j] < lvl - thr) or (side < 0 and x["h"][j] > lvl + thr) or (
                                thr == 0 and ((side > 0 and x["l"][j] <= lvl) or (side < 0 and x["h"][j] >= lvl))):
                            fill_i = j
                            break
                    if fill_i < 0:
                        continue
                    fill = min(x["o"][fill_i], lvl) if side > 0 else max(x["o"][fill_i], lvl)
                else:
                    fill_i, fill = ei, x["o"][ei]
                if any(ex <= fill_i for ex in ex_idx):
                    continue
                if entry_mode == "FB":
                    ext = h[i:k + 1].max() if bside > 0 else lo[i:k + 1].min()
                    bc = (ext - fill) if side < 0 else (fill - ext)
                else:
                    bc = (fill - lo[k]) if side > 0 else (h[k] - fill)
                stops = np.array([bc if bc > 0 else 0.5 * a, 0.5 * a, a, 1.5 * a, 2 * a])
                stops = np.maximum(stops, E.MIN_STOP_PCT * fill)
                if STRICT:
                    raw = E.simulate(x["h"], x["l"], fill_i + 1, fill, side, stops, targets, ex_idx, 0.0)
                    hit = (x["l"][fill_i] <= fill - stops) if side > 0 else (x["h"][fill_i] >= fill + stops)
                    nper = len(E.TARGETS) * len(E.EXITS)
                    for si in range(len(stops)):
                        if hit[si]:
                            raw[si * nper:(si + 1) * nper] = -stops[si]
                        elif CLOSE_RULE:
                            cfb = x["c"][fill_i]
                            for ti, tg in enumerate(E.TARGETS):
                                if np.isfinite(tg) and side * (cfb - fill) >= tg * stops[si]:
                                    raw[si * nper + ti * len(E.EXITS):si * nper + (ti + 1) * len(E.EXITS)] = tg * stops[si]
                else:
                    raw = E.simulate(x["h"], x["l"], fill_i, fill, side, stops, targets, ex_idx, 0.0)
                raw = E.time_exit_fill(raw, x["c"], list(ex_idx), fill, side)
                pnl = (raw - E.COST_PCT * fill) / fill * 100
                rng = h[k] - lo[k]
                body = abs(c[k] - o[k]) / rng if rng > 0 else 0
                cl = (c[k] - lo[k]) / rng if rng > 0 else 0.5
                vwap = pv[k] / cv[k] if cv[k] > 0 else c[k]
                vavg = v[max(0, i - 20):i].mean() if i > 0 else v[i]
                sil_ok = False
                if sind is not None:
                    sm = sx["m"]
                    si = np.searchsorted(sm, s1[i]) - 1
                    if si >= 0:
                        sc = sx["c"][si]
                        sil_ok = (sc > sind[0]) if bside > 0 else (sc < sind[1])
                        if entry_mode == "FB":
                            sil_ok = not sil_ok  # silver did NOT confirm the break we fade
                atrp = cx["atrp"] if cx is not None else np.nan
                ev.append({
                    "day": x["day"], "t": s1[k], "side": side, "level": lvl, "entry": fill,
                    "f_trend20": cx is not None and cx["trend20"] == side,
                    "f_trend5": cx is not None and cx["trend5"] == side,
                    "f_trend50": cx is not None and cx.get("trend50", 0) == side,
                    "f_pddir": cx is not None and cx["pd_dir"] == side,
                    "f_isdir": np.sign(close_re - x["o"][0]) == side,
                    "f_isloc": (isloc >= 0.7) if side > 0 else (isloc <= 0.3),
                    "f_gap": np.sign(gap) == side,
                    "f_vwap": (c[k] - vwap) * side > 0,
                    "f_ema": (c[k] - em[k]) * side > 0,
                    "f_rsi": (rs[k] - 50) * side > 5,
                    "f_adx": adx[k] > 20,
                    "f_vol": v[i] > 1.5 * vavg,
                    "f_body": body >= 0.6,
                    "f_cloc": (cl >= 0.7) if side > 0 else (cl <= 0.3),
                    "f_narrow": np.isfinite(atrp) and (ih - il) / close_re < 0.5 * atrp,
                    "f_wide": np.isfinite(atrp) and (ih - il) / close_re >= 0.5 * atrp,
                    "f_noext": abs(c[i] - lvl) <= 0.5 * a,
                    "f_early": s1[i] <= re + 90,
                    "f_extreme": lvl in (ih, il),
                    "f_silver": sil_ok,
                    "f_long": side > 0, "f_short": side < 0,
                })
                outs.append(pnl)
    return pd.DataFrame(ev), (np.array(outs) if outs else np.empty((0, len(E.OUT_COLS))))


def add_trend50(ctx: pd.DataFrame, days) -> pd.DataFrame:
    rows = [{"day": x["day"], "seg": x["seg"], "c": x["c"][-1]} for x in days]
    dd = pd.DataFrame(rows).set_index("day")
    same = dd["seg"].eq(dd["seg"].shift())
    adj = (1 + (dd["c"] / dd["c"].shift() - 1).where(same, 0.0).fillna(0.0)).cumprod()
    ctx = ctx.copy()
    ctx["trend50"] = np.sign(adj - adj.rolling(50, min_periods=40).mean()).shift()
    return ctx

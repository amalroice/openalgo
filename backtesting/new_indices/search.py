"""Intraday edge search on NIFTYNXT50, FINNIFTY and MIDCPNIFTY (5m spot), cross-checked on NIFTY,
BANKNIFTY and SENSEX (2026-12-06).

Families
  index_ideas.py  GAP, ANCH (move since the open), SWEEP (PDH/PDL fake-out), ORB, STRETCH, RSI
  TREND           first k x ATR move from the 09:15 open inside a window, go with it (trend_day.py)
  FVG             ICT fair value gap: 3-candle gap after a displacement candle, limit entry on the
                  retest of the gap, stop beyond it; windows include the "silver bullet" hours
                  10:00-11:00 and 13:30-14:30
  BOS             smart-money break of structure: close beyond the last confirmed 5m swing, limit
                  entry on a 50 / 61.8% pullback of the breaking leg, stop past the leg's origin
  JUDAS           ICT opening fake-out: a candle runs past the opening range by <= q ATR and
                  closes back inside -> fade it (index_ideas' sweep engine on OR levels)
Fills: market entries at the next bar's open; limit entries need a trade THROUGH the level and a
stop touched on the fill bar counts as hit; stop before target on a bar touching both; flat by
15:15. Cost COST_PCT of the entry a round trip (0.02%: ~5 pts NIFTY, ~5.5 FINNIFTY, ~14 NXT50).
Train 2016-2023 (MIDCPNIFTY 2022-2023), test 2024-2026-12-04. P&L in % of the index.

Run:  uv run python backtesting/new_indices/search.py [NAME ...]
Out:  out/<NAME>_rows.csv (one row per config), out/<NAME>_trades.pkl ({(cfg, k): (dates, pnl%)})
"""

from __future__ import annotations

import itertools
import pickle
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backtesting/index_intraday"))
import index_ideas as X  # noqa: E402
import trend_day as T  # noqa: E402

OUT = HERE / "out"
COST_PCT = 0.02          # percent of the entry, round trip
NAN = np.nan
NEW = {"NIFTYNXT50": HERE / "data/NIFTYNXT50_5m.parquet", "FINNIFTY": HERE / "data/FINNIFTY_5m.parquet",
       "MIDCPNIFTY": HERE / "data/MIDCPNIFTY_5m.parquet"}
OLD = {"NIFTY": "NIFTY_NSE_INDEX", "BANKNIFTY": "BANKNIFTY_NSE_INDEX", "SENSEX": "SENSEX_BSE_INDEX"}


# ============================================================================= data
def load(name: str) -> dict:
    path = NEW.get(name) or (X.DATA / f"{OLD[name]}.parquet")
    d = pd.read_parquet(path)
    d.index = pd.to_datetime(d.index)
    if d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[d.index.dayofweek < 5]
    mod_all = d.index.hour * 60 + d.index.minute
    last_close = d["close"].groupby(d.index.normalize()).last()
    d = d[(mod_all >= 555) & (mod_all < X.SQ_OFF)]
    # drop absurd bars (range > 10x the session's median range), as the live harnesses do
    day0 = d.index.normalize()
    span = d["high"] - d["low"]
    med = span.groupby(day0).transform("median")
    d = d[~((span > 10 * med) & (med > 0))]
    cnt = d.groupby(d.index.normalize())["close"].transform("size")
    d = d[cnt >= 40]                                             # skip half / broken sessions
    idx = d.index
    mod = np.asarray(idx.hour * 60 + idx.minute)
    uniq, day = np.unique(idx.normalize().to_numpy(), return_inverse=True)
    n = len(uniq)
    ds = np.searchsorted(day, np.arange(n))
    de = np.r_[ds[1:], len(day)]
    o, h, lo, c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    dh, dl, dc = np.maximum.reduceat(h, ds), np.minimum.reduceat(lo, ds), c[de - 1]
    pc = np.r_[NAN, last_close.reindex(pd.DatetimeIndex(uniq)).to_numpy()[:-1]]
    return {"name": name, "o": o, "h": h, "lo": lo, "c": c, "mod": mod, "day": day, "ds": ds, "de": de,
            "dates": uniq, "n": n, "atr": pd.Series(dh - dl).rolling(14).mean().shift(1).to_numpy(),
            "pdh": np.r_[NAN, dh[:-1]], "pdl": np.r_[NAN, dl[:-1]], "pc": pc, "dc": dc,
            "key": day.astype(np.int64) * 1440 + mod}


# ============================================================================= limit-entry engine
@nb.njit(cache=True)
def sim_px(o, h, lo, c, e, side, ent, sp, tp, x, cost_pct):
    """Trades already filled at price ent on bar e (a limit fill). Stop on the fill bar counts."""
    out = np.empty(len(e))
    for k in range(len(e)):
        s, ex = side[k], np.nan
        for i in range(e[k], x[k] + 1):
            if s > 0:
                if lo[i] <= sp[k]:
                    ex = min(o[i], sp[k]) if i > e[k] else sp[k]
                elif i > e[k] and tp[k] == tp[k] and h[i] > tp[k]:
                    ex = max(o[i], tp[k])
            else:
                if h[i] >= sp[k]:
                    ex = max(o[i], sp[k]) if i > e[k] else sp[k]
                elif i > e[k] and tp[k] == tp[k] and lo[i] < tp[k]:
                    ex = min(o[i], tp[k])
            if ex == ex:
                break
        if ex != ex:
            ex = c[x[k]]
        out[k] = s * (ex - ent[k]) / ent[k] * 100 - cost_pct
    return out


@nb.njit(cache=True)
def _fvg(o, h, lo, c, ds, de, mod, atr, w0, w1, disp, gmin, mid_entry, valid, stop_mode, trend):
    """First filled FVG retest a day. Returns fill bar, side, entry, stop (all per day, -1 = none)."""
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    ent = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for d in range(n):
        a = atr[d]
        if a != a:
            continue
        i = ds[d] + 2
        last = de[d] - 1
        while i < last:
            if mod[i] + 5 < w0:
                i += 1
                continue
            if mod[i] + 5 > w1:
                break
            body = abs(c[i - 1] - o[i - 1])
            s = 0.0
            if lo[i] > h[i - 2] and c[i - 1] > o[i - 1] and body >= disp * a and lo[i] - h[i - 2] >= gmin * a:
                s = 1.0
                top, bot = lo[i], h[i - 2]
            elif h[i] < lo[i - 2] and c[i - 1] < o[i - 1] and body >= disp * a and lo[i - 2] - h[i] >= gmin * a:
                s = -1.0
                top, bot = lo[i - 2], h[i]
            if s != 0.0 and trend == 1:
                if s * (c[i] - o[ds[d]]) <= 0:
                    s = 0.0
            if s == 0.0:
                i += 1
                continue
            if mid_entry:
                lim = (top + bot) / 2
            else:
                lim = top if s > 0 else bot
            if stop_mode == 0:
                stp = (bot - 0.02 * a) if s > 0 else (top + 0.02 * a)
            else:
                stp = (lo[i - 1] - 0.02 * a) if s > 0 else (h[i - 1] + 0.02 * a)
            filled = -1
            j = i + 1
            while j <= min(i + valid, last - 1):
                if (s > 0 and lo[j] <= stp) or (s < 0 and h[j] >= stp):
                    # stop touched before / on the touch of the limit: count as a fill + stop if limit crossed
                    if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                        filled = j
                    break
                if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                    filled = j
                    break
                j += 1
            if filled >= 0:
                px = min(o[filled], lim) if s > 0 else max(o[filled], lim)
                if s * (px - stp) > 0:
                    e[d], side[d], ent[d], sp[d] = filled, s, px, stp
                    break
            i = j + 1 if filled < 0 else last
    return e, side, ent, sp


@nb.njit(cache=True)
def _bos(o, h, lo, c, ds, de, mod, atr, w0, w1, nf, retr, valid, minleg):
    """Break of a confirmed nf-bar fractal swing, limit at retr of the breaking leg, stop past the leg origin."""
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    ent = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for d in range(n):
        a = atr[d]
        if a != a:
            continue
        sh, sl = np.nan, np.nan          # last confirmed swing high / low today
        shi, sli = -1, -1
        last = de[d] - 1
        i = ds[d] + 2 * nf
        while i < last:
            p = i - nf                    # fractal centre confirmed at bar i
            if p - nf >= ds[d]:
                ish, isl = True, True
                for q in range(p - nf, p + nf + 1):
                    if q != p and h[q] >= h[p]:
                        ish = False
                    if q != p and lo[q] <= lo[p]:
                        isl = False
                if ish:
                    sh, shi = h[p], p
                if isl:
                    sl, sli = lo[p], p
            if mod[i] + 5 < w0 or mod[i] + 5 > w1:
                if mod[i] + 5 > w1:
                    break
                i += 1
                continue
            s = 0.0
            if sh == sh and c[i] > sh and c[i - 1] <= sh:
                s = 1.0
                org = lo[shi]
                for q in range(shi, i + 1):
                    org = min(org, lo[q])
                tip = h[i]
            elif sl == sl and c[i] < sl and c[i - 1] >= sl:
                s = -1.0
                org = h[sli]
                for q in range(sli, i + 1):
                    org = max(org, h[q])
                tip = lo[i]
            if s == 0.0 or abs(tip - org) < minleg * a:
                i += 1
                continue
            lim = tip - s * retr * abs(tip - org)
            stp = org - s * 0.02 * a
            filled = -1
            j = i + 1
            while j <= min(i + valid, last - 1):
                if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                    filled = j
                    break
                j += 1
            if filled >= 0:
                px = min(o[filled], lim) if s > 0 else max(o[filled], lim)
                if s * (px - stp) > 0:
                    e[d], side[d], ent[d], sp[d] = filled, s, px, stp
                    break
            if s > 0:
                sh = np.nan
            else:
                sl = np.nan
            i = j + 1 if filled < 0 else last
    return e, side, ent, sp


FVG_WIN = {"0930-1100": (570, 660), "SB1000-1100": (600, 660), "1100-1300": (660, 780),
           "SB1330-1430": (810, 870), "0930-1430": (570, 870)}


def fam_fvg(D):
    for (wn, (w0, w1)), disp, mid, valid, stp, trend in itertools.product(
            FVG_WIN.items(), (0.05, 0.1, 0.15), (False, True), (6, 12), (0, 1), (0, 1)):
        e, side, ent, sp = _fvg(D["o"], D["h"], D["lo"], D["c"], D["ds"], D["de"], D["mod"], D["atr"], w0, w1,
                                disp, 0.01, mid, valid, stp, trend)
        days = np.flatnonzero(e >= 0)
        if len(days) < 50:
            continue
        for tg in ("R1", "R1.5", "R2", "R3", "none"):
            yield (f"FVG {wn} d{disp} {'mid' if mid else 'edge'} v{valid} {'gap' if stp == 0 else 'disp'}-stop "
                   f"{'trend' if trend else 'any'} {tg}", None, days, e[days], side[days], ent[days], sp[days], tg)


BOS_WIN = {"0945-1200": (585, 720), "1100-1400": (660, 840), "0945-1400": (585, 840)}


def fam_bos(D):
    for (wn, (w0, w1)), nf, retr, valid, minleg in itertools.product(
            BOS_WIN.items(), (2, 3), (0.382, 0.5, 0.618), (6, 12), (0.1, 0.2)):
        e, side, ent, sp = _bos(D["o"], D["h"], D["lo"], D["c"], D["ds"], D["de"], D["mod"], D["atr"], w0, w1,
                                nf, retr, valid, minleg)
        days = np.flatnonzero(e >= 0)
        if len(days) < 50:
            continue
        for tg in ("R1", "R1.5", "R2", "R3", "none"):
            yield (f"BOS {wn} f{nf} r{retr} v{valid} leg{minleg} {tg}", None, days, e[days], side[days], ent[days],
                   sp[days], tg)


def fam_trend(D):
    """Market-entry family in index_ideas' yield layout."""
    for k, s, tg, (w0, w1) in itertools.product((0.3, 0.4, 0.5, 0.6, 0.7), (0.2, 0.3, 0.4, 0.5),
                                                ("none", "R1", "R2", "R3"),
                                                ((645, 840), (615, 840), (645, 900), (720, 900))):
        e, side = T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], k, w0, w1)
        days = np.flatnonzero((e >= 0) & (e < D["de"]))
        e, side = e[days], side[days]
        sd = s * D["atr"][days]
        yield (f"TREND {w0}-{w1} s{s} {tg}", k, days, e, side, sd, X.tgt_price(D["o"][e], side, sd, tg),
               D["de"][days] - 1)


def fam_judas(D):
    """Opening-range fake-out, faded: index_ideas' _sweep engine with OR high/low as the levels."""
    a = D["atr"]
    for N in (15, 30, 60):
        r1 = X.at(D, 555 + N)
        orh = np.full(D["n"], NAN)
        orl = np.full(D["n"], NAN)
        for d in np.flatnonzero(r1 > D["ds"]):
            orh[d] = D["h"][D["ds"][d]:r1[d]].max()
            orl[d] = D["lo"][D["ds"][d]:r1[d]].min()
        for tf, cut, b, tg in itertools.product((1, 3), (690, 780), (0.03, 0.1), ("R1", "R1.5", "R2", "mid", "other")):
            for q in (0.05, 0.1, 0.2):
                e, side, ext = X._sweep(D["h"], D["lo"], D["c"], D["o"], D["ds"], D["de"], D["mod"], orh, orl, a, tf,
                                        555 + N, cut, q)
                days = np.flatnonzero(e >= 0)
                e, side, ext = e[days], side[days], ext[days]
                sp = ext - side * b * a[days]
                ent = D["o"][e]
                sd = side * (ent - sp)
                if tg == "mid":
                    tp = (orh[days] + orl[days]) / 2
                elif tg == "other":
                    tp = np.where(side > 0, orh[days], orl[days])
                else:
                    tp = X.tgt_price(ent, side, sd, tg)
                ok = (sd > 0) & (side * (tp - ent) > 0)
                yield f"JUDAS or{N} tf{tf * 5} cut{cut} b{b} {tg}", q, days[ok], e[ok], side[ok], sd[ok], tp[ok], \
                    D["de"][days][ok] - 1


# ============================================================================= scoring
def main() -> None:
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(NEW) + list(OLD)
    for name in names:
        D = load(name)
        te_day = D["dates"] >= X.TEST_START
        ctx = {"name": name, "rows": [], "keep": {}, "wk_tr": max((~te_day).sum() / 5, 1), "wk_te": te_day.sum() / 5}
        market = (*X.IDEAS, fam_trend, fam_judas)
        for fam in market:
            for label, k, days, e, side, sd, tp, x in fam(D):
                if len(e) < 50:
                    continue
                side = side.astype(float)
                sp = D["o"][e] - side * sd
                p = X.sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side, sp, np.asarray(tp, float),
                          np.asarray(x, np.int64), 0.0) - COST_PCT
                X.add(ctx, label, k, D["dates"][days], p)
            sys.stdout.write(f"{name} {fam.__name__}: {len(ctx['rows'])} rows\n")
            sys.stdout.flush()
        for fam in (fam_fvg, fam_bos):
            for label, k, days, e, side, ent, sp, tg in fam(D):
                sd = side * (ent - sp)
                tp = X.tgt_price(ent, side, sd, tg)
                p = sim_px(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side.astype(float), ent, sp,
                           np.asarray(tp, float), (D["de"][days] - 1).astype(np.int64), COST_PCT)
                X.add(ctx, label, k, D["dates"][days], p)
            sys.stdout.write(f"{name} {fam.__name__}: {len(ctx['rows'])} rows\n")
            sys.stdout.flush()
        X.COST_PTS[name] = 0.0
        for label, k, dates, p in X.rsi_family(D):
            X.add(ctx, label, k, dates, p - COST_PCT)
        sys.stdout.write(f"{name} rsi: {len(ctx['rows'])} rows, {len(ctx['keep'])} kept\n")
        pd.DataFrame(ctx["rows"]).to_csv(OUT / f"{name}_rows.csv", index=False)
        with open(OUT / f"{name}_trades.pkl", "wb") as f:
            pickle.dump(ctx["keep"], f)


if __name__ == "__main__":
    main()

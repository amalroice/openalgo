"""Different intraday ideas on MCX gold / silver / crude / natural gas, flat by the close.

Ideas (one trade per day per idea at most):
  GAP    09:00 open gap vs previous close (>= k daily ATR): fade or follow.
  ANCH   at an anchor time (London open, 15:00, 17:00, US exchange open, US stock open), the move
         since the day's open (>= k ATR): trade with it or against it.
  SWEEP  a candle pokes above PDH (below PDL) by <= q ATR and closes back inside: fade it.
  VWAP   close stretched >= k ATR from the session VWAP: fade or follow.
  EVENT  US weekly inventory (crude Wed, natural gas Thu, 10:30 New York): range of the first
         N minutes, then breakout (first close beyond) or fade of the first move.
  ORB    09:00 opening range (15/30/60 min): first 5m close beyond, stop other side or mid.

Fills: market entries at the next 5m bar's open; stop and target checked on every 5m bar
after; a bar touching both counts as the stop; a target needs a trade beyond it; a stop
gapped through fills at the open. Cost 0.025% + 2 ticks (>= 0.02%) a round trip, using the
real (unadjusted) price. Bars: back-adjusted 5m (ratio, so % moves are real).
ATR = mean daily high-low of the previous 14 days. Train 2016-2023, test 2024-2026.

Run:  uv run python backtesting/mcx_intraday/ideas.py GOLD SILVER CRUDEOIL NATURALGAS
Output: out/ideas_<NAME>.csv, out/ideas_trades.pkl (trades of configs passing train)
"""

from __future__ import annotations

import itertools
import pickle
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gold_swing"))
import swing as S  # noqa: E402

TICK = {"GOLD": 1.0, "SILVER": 1.0, "CRUDEOIL": 1.0, "NATURALGAS": 0.1}
TEST_START = np.datetime64("2024-01-01")
NYC, LDN = ZoneInfo("America/New_York"), ZoneInfo("Europe/London")
NAN = np.nan


# ----------------------------------------------------------------------------- data

def slip_pct(name: str) -> float:
    raw = pd.read_parquet(S.READY / f"{name}_5m.parquet", columns=["close"])
    return max(2 * TICK[name] / float(raw["close"].iloc[-40000:].median()) * 100, 0.02)


def load(name: str) -> dict:
    d = S.continuous(name)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    idx = d.index
    dates = idx.normalize()
    uniq, day = np.unique(dates.to_numpy(), return_inverse=True)
    n = len(uniq)
    ds = np.searchsorted(day, np.arange(n))
    de = np.r_[ds[1:], len(day)]
    o, h, lo, c, v = (d[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume"))
    mod = (idx.hour * 60 + idx.minute).to_numpy()
    dh = np.maximum.reduceat(h, ds)
    dl = np.minimum.reduceat(lo, ds)
    dc = c[de - 1]
    rng = pd.Series(dh - dl).rolling(14).mean().shift(1).to_numpy()
    pdh, pdl, pc = np.r_[NAN, dh[:-1]], np.r_[NAN, dl[:-1]], np.r_[NAN, dc[:-1]]
    py = [pd.Timestamp(u).to_pydatetime() for u in uniq]
    us = np.array([bool(datetime(t.year, t.month, t.day, 12, tzinfo=NYC).dst()) for t in py])
    uk = np.array([bool(datetime(t.year, t.month, t.day, 12, tzinfo=LDN).dst()) for t in py])
    wd = np.array([t.weekday() for t in py])
    ny = np.where(us, 570, 630)  # New York minute 0 in IST minutes - 9:30 ET = 19:00 IST (EDT)
    return {"name": name, "o": o, "h": h, "lo": lo, "c": c, "v": v, "mod": mod, "day": day, "ds": ds, "de": de, "dates": uniq,
                "atr": rng, "pdh": pdh, "pdl": pdl, "pc": pc, "us": us, "uk": uk, "wd": wd,
                "ny_off": ny, "key": day.astype(np.int64) * 1440 + mod, "n": n}


def at(D, minute):
    """Per day: index of the first bar at or after IST minute (array or scalar); -1 if none."""
    m = np.broadcast_to(np.asarray(minute, np.int64), (D["n"],))
    i = np.searchsorted(D["key"], np.arange(D["n"], dtype=np.int64) * 1440 + m)
    return np.where(i < D["de"], i, -1)


def anchors(D):
    us_off = np.where(D["us"], 570, 630)   # add to ET minutes -> IST minutes
    return {"LON": np.where(D["uk"], 750, 810), "1500": np.full(D["n"], 900), "1700": np.full(D["n"], 1020),
            "USX": 8 * 60 + (20 if D["name"] in ("GOLD", "SILVER") else 60) + us_off,
            "US930": 570 + us_off}


# ----------------------------------------------------------------------------- simulator

@nb.njit(cache=True)
def sim(o, h, lo, c, e, side, sp, tp, x, cost):
    out = np.empty(len(e))
    for k in range(len(e)):
        s, entry, ex = side[k], o[e[k]], np.nan
        for i in range(e[k], x[k] + 1):
            if s > 0:
                if lo[i] <= sp[k]:
                    ex = min(o[i], sp[k]) if i > e[k] else sp[k]
                elif tp[k] == tp[k] and h[i] > tp[k]:
                    ex = max(o[i], tp[k]) if i > e[k] else tp[k]
            else:
                if h[i] >= sp[k]:
                    ex = max(o[i], sp[k]) if i > e[k] else sp[k]
                elif tp[k] == tp[k] and lo[i] < tp[k]:
                    ex = min(o[i], tp[k]) if i > e[k] else tp[k]
            if ex == ex:
                break
        if ex != ex:
            ex = c[x[k]]
        out[k] = s * (ex - entry) / entry * 100 - cost
    return out


def bracket(D, e, side, stop_d, tgt):
    """stop_d: distance in price from the entry open; tgt: ('R', r) or absolute price array."""
    entry = D["o"][e]
    sp = entry - side * stop_d
    if isinstance(tgt, tuple):
        tp = entry + side * tgt[1] * stop_d if tgt[1] > 0 else np.full(len(e), NAN)
    else:
        tp = tgt
    return sp, tp


def exit_idx(D, days, ex):
    """Exit bar (inclusive) per selected day: bar before IST minute ex, or the day's last bar."""
    last = D["de"][days] - 1
    if ex == "close":
        return last
    i = at(D, ex)[days] - 1
    return np.where(i >= 0, np.minimum(i, last), last)


# ----------------------------------------------------------------------------- ideas

def idea_gap(D):
    ds, o0, pc, a = D["ds"], D["o"][D["ds"]], D["pc"], D["atr"]
    gap = o0 - pc
    first_mod = D["mod"][ds]
    for k, mode, dly, s, tg, ex in itertools.product((0.15, 0.3, 0.5), ("fade", "follow"), (5, 15, 30),
                                                    (0.3, 0.5, 0.8), ("R0.5", "R1", "R1.5", "fill"),
                                                    (780, 1020, "close")):
        if tg == "fill" and mode == "follow":
            continue
        ok = np.abs(gap) >= k * a
        e = at(D, first_mod + dly)
        days = np.flatnonzero(ok & (e >= 0) & ~np.isnan(a))
        e = e[days]
        side = -np.sign(gap[days]) if mode == "fade" else np.sign(gap[days])
        sd = s * a[days]
        t = pc[days] if tg == "fill" else ("R", float(tg[1:]))
        x = exit_idx(D, days, ex)
        keep = (x >= e) & (side != 0)
        yield f"GAP k{k} {mode} d{dly} s{s} {tg} x{ex}", days[keep], e[keep], side[keep], sd[keep], \
            (t[keep] if tg == "fill" else t), x[keep]


def idea_anchor(D):
    A = anchors(D)
    o0 = D["o"][D["ds"]]
    a = D["atr"]
    for an, k, mode, s, tg, hold in itertools.product(A, (0.3, 0.5, 0.8), ("with", "against"), (0.3, 0.5, 0.8),
                                                    ("R0.5", "R1", "R1.5", "none"), (60, 120, 240, "close")):
        t = at(D, A[an])
        days = np.flatnonzero((t > D["ds"]) & ~np.isnan(a))
        e = t[days]
        mv = D["c"][e - 1] - o0[days]
        ok = np.abs(mv) >= k * a[days]
        days, e, mv = days[ok], e[ok], mv[ok]
        side = np.sign(mv) if mode == "with" else -np.sign(mv)
        last = D["de"][days] - 1
        if hold == "close":
            x = last
        else:
            xi = at(D, A[an] + hold)[days]
            x = np.minimum(np.where(xi > 0, xi - 1, last), last)
        sd = s * a[days]
        tt = ("R", 0.0) if tg == "none" else ("R", float(tg[1:]))
        keep = x >= e
        yield f"ANCH {an} k{k} {mode} s{s} {tg} h{hold}", days[keep], e[keep], side[keep], sd[keep], tt, x[keep]


@nb.njit(cache=True)
def _sweep(h, lo, c, ds, de, mod, pdh, pdl, atr, tf, w0, w1, q):
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    ext = np.full(n, np.nan)
    for k in range(n):
        if pdh[k] != pdh[k] or atr[k] != atr[k]:
            continue
        o0 = c[ds[k]]
        if not (pdl[k] < o0 < pdh[k]):
            continue
        i = ds[k]
        while i < de[k]:
            j = min(i + tf, de[k]) - 1            # tf-bar candle [i, j]
            hh, ll = -1e18, 1e18
            for t in range(i, j + 1):
                hh = max(hh, h[t])
                ll = min(ll, lo[t])
            if mod[i] >= w0 and mod[i] < w1 and j + 1 < de[k]:
                if hh > pdh[k] and hh - pdh[k] <= q * atr[k] and c[j] < pdh[k]:
                    e[k], side[k], ext[k] = j + 1, -1.0, hh
                    break
                if ll < pdl[k] and pdl[k] - ll <= q * atr[k] and c[j] > pdl[k]:
                    e[k], side[k], ext[k] = j + 1, 1.0, ll
                    break
            if hh > pdh[k] + q * atr[k] or ll < pdl[k] - q * atr[k]:
                break                                 # real breakout first: no sweep trade that day
            i = j + 1
    return e, side, ext


WIN = {"IN": (0, 1020), "EVE": (1020, 1440), "ALL": (0, 1440)}


def idea_sweep(D):
    a = D["atr"]
    for tf, w, q, b, tg in itertools.product((1, 3), WIN, (0.1, 0.25, 0.5), (0.05, 0.15),
                                             ("R0.5", "R0.75", "R1", "R1.5", "mid")):
        e, side, ext = _sweep(D["h"], D["lo"], D["c"], D["ds"], D["de"], D["mod"], D["pdh"], D["pdl"], a,
                              tf, WIN[w][0], WIN[w][1], q)
        days = np.flatnonzero(e >= 0)
        e, side, ext = e[days], side[days], ext[days]
        sp = ext - side * b * a[days]
        sd = side * (D["o"][e] - sp)
        keep = sd > 0
        mid = (D["pdh"][days] + D["pdl"][days]) / 2
        tt = mid[keep] if tg == "mid" else ("R", float(tg[1:]))
        yield f"SWEEP tf{tf * 5} {w} q{q} b{b} {tg}", days[keep], e[keep], side[keep], sd[keep], tt, \
            D["de"][days][keep] - 1


@nb.njit(cache=True)
def _vwap(h, lo, c, v, ds, de, mod, atr, k, w0, w1):
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    vw = np.full(n, np.nan)
    for d in range(n):
        if atr[d] != atr[d]:
            continue
        pv, vv = 0.0, 0.0
        for i in range(ds[d], de[d] - 1):
            tpx = (h[i] + lo[i] + c[i]) / 3
            pv += tpx * max(v[i], 1.0)
            vv += max(v[i], 1.0)
            vwap = pv / vv
            if mod[i] >= w0 and mod[i] < w1 and i - ds[d] >= 6:
                dev = c[i] - vwap
                if abs(dev) >= k * atr[d]:
                    e[d], side[d], vw[d] = i + 1, -np.sign(dev), vwap
                    break
    return e, side, vw


def idea_vwap(D):
    a = D["atr"]
    for k, w, mode, s, tg in itertools.product((0.3, 0.5, 0.75, 1.0), WIN, ("fade", "follow"), (0.25, 0.5),
                                              ("vwap", "half", "R1", "R0.5")):
        if mode == "follow" and tg in ("vwap", "half"):
            continue
        e, side, vw = _vwap(D["h"], D["lo"], D["c"], D["v"], D["ds"], D["de"], D["mod"], a, k, WIN[w][0], WIN[w][1])
        days = np.flatnonzero(e >= 0)
        e, side, vw = e[days], side[days], vw[days]
        if mode == "follow":
            side = -side
        sd = s * a[days]
        ent = D["o"][e]
        if tg == "vwap":
            tt = vw
        elif tg == "half":
            tt = (ent + vw) / 2
        else:
            tt = ("R", float(tg[1:]))
        if not isinstance(tt, tuple):
            keep = side * (tt - ent) > 0
            tt = tt[keep]
        else:
            keep = np.ones(len(e), bool)
        yield f"VWAP k{k} {w} {mode} s{s} {tg}", days[keep], e[keep], side[keep], sd[keep], tt, \
            D["de"][days][keep] - 1


def idea_event(D):
    wdx = {"CRUDEOIL": 2, "NATURALGAS": 3}.get(D["name"])
    if wdx is None:
        return
    rel = np.where(D["us"], 1200, 1260)  # 10:30 ET -> 20:00 IST (EDT) / 21:00 IST (EST)
    xat = {ex: at(D, rel + ex) for ex in (120, 240)}
    for N, mode, stop, r, ex in itertools.product((5, 15, 30), ("break", "fade"), ("other", "mid"),
                                                 (0.5, 1.0, 1.5, 2.0), (120, 240, "close")):
        r0, r1 = at(D, rel), at(D, rel + N)
        days = np.flatnonzero((D["wd"] == wdx) & (r0 >= 0) & (r1 > r0))
        es, sides, sds, xs, dd = [], [], [], [], []
        for d in days:
            i0, i1 = r0[d], r1[d]
            if D["mod"][i0] != rel[d]:
                continue
            hi, lo_ = D["h"][i0:i1].max(), D["lo"][i0:i1].min()
            last = D["de"][d] - 1
            xe = last if ex == "close" else min(last, max(i1, xat[ex][d] - 1 if xat[ex][d] > 0 else last))
            if mode == "fade":
                s_ = -np.sign(D["c"][i1 - 1] - D["o"][i0])
                if s_ == 0:
                    continue
                e = i1
                ref = hi if s_ < 0 else lo_
            else:
                cc = D["c"][i1:xe]
                br = np.flatnonzero((cc > hi) | (cc < lo_))
                if not len(br):
                    continue
                j = i1 + br[0]
                s_ = 1.0 if D["c"][j] > hi else -1.0
                e = j + 1
                ref = lo_ if s_ > 0 else hi
            if e > xe:
                continue
            ent = D["o"][e]
            spx = ref if stop == "other" else (hi + lo_) / 2
            sd = s_ * (ent - spx)
            if sd <= 0:
                continue
            es.append(e)
            sides.append(s_)
            sds.append(sd)
            xs.append(xe)
            dd.append(d)
        yield f"EVENT N{N} {mode} {stop} R{r} x{ex}", np.array(dd, int), np.array(es, int), np.array(sides), \
            np.array(sds), ("R", r), np.array(xs, int)


def idea_orb(D):
    for N, stop, r, cut in itertools.product((15, 30, 60), ("other", "mid"), (0.5, 0.75, 1.0, 1.5, 2.0),
                                             (780, 1020, 1440)):
        dd, es, sides, sds, xs = [], [], [], [], []
        first = D["mod"][D["ds"]]
        r1 = at(D, first + N)
        for d in np.flatnonzero(r1 > D["ds"]):
            i0, i1 = D["ds"][d], r1[d]
            hi, lo_ = D["h"][i0:i1].max(), D["lo"][i0:i1].min()
            last = D["de"][d] - 1
            cc, mm = D["c"][i1:last], D["mod"][i1:last]
            br = np.flatnonzero(((cc > hi) | (cc < lo_)) & (mm < cut))
            if not len(br):
                continue
            j = i1 + br[0]
            s_ = 1.0 if D["c"][j] > hi else -1.0
            e = j + 1
            if e > last:
                continue
            spx = (lo_ if s_ > 0 else hi) if stop == "other" else (hi + lo_) / 2
            sd = s_ * (D["o"][e] - spx)
            if sd <= 0:
                continue
            dd.append(d)
            es.append(e)
            sides.append(s_)
            sds.append(sd)
            xs.append(last)
        yield f"ORB N{N} {stop} R{r} cut{cut}", np.array(dd, int), np.array(es, int), np.array(sides), \
            np.array(sds), ("R", r), np.array(xs, int)


IDEAS = (idea_gap, idea_anchor, idea_sweep, idea_vwap, idea_event, idea_orb)


# ----------------------------------------------------------------------------- evaluate

def stats(p):
    if len(p) == 0:
        return 0, NAN, NAN
    gl = -p[p < 0].sum()
    return len(p), (p > 0).mean() * 100, (p[p > 0].sum() / gl) if gl > 0 else np.inf


def main() -> None:
    keep_trades = {}
    for name in sys.argv[1:]:
        D = load(name)
        cost = S.COST + slip_pct(name)
        dates = D["dates"]
        te_day = dates >= TEST_START
        wk_tr, wk_te = (~te_day).sum() / 5, te_day.sum() / 5
        rows = []
        for idea in IDEAS:
            for label, days, e, side, sd, tgt, x in idea(D):
                if len(e) < 80:
                    continue
                side = side.astype(float)
                sp, tp = bracket(D, e, side, sd, tgt)
                p = sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side, sp, tp.astype(float),
                        x.astype(np.int64), cost)
                te = te_day[days]
                n1, w1, f1 = stats(p[~te])
                n2, w2, f2 = stats(p[te])
                n3, w3, f3 = stats(p)
                rows.append({"name": name, "cfg": label, "tr_n": n1, "tr_win": round(w1, 1), "tr_pf": round(f1, 2),
                             "tr_tpw": round(n1 / wk_tr, 2), "te_n": n2, "te_win": round(w2, 1),
                             "te_pf": round(f2, 2), "te_tpw": round(n2 / wk_te, 2), "all_win": round(w3, 1),
                             "all_pf": round(f3, 2), "avg": round(p.mean(), 3)})
                if w1 >= 55 and f1 >= 1.15:
                    keep_trades[(name, label)] = (dates[days], side, p)
            sys.stdout.write(f"{name} {idea.__name__}: {len(rows)} rows\n")
            sys.stdout.flush()
        df = pd.DataFrame(rows)
        (HERE / "out").mkdir(exist_ok=True)
        df.to_csv(HERE / "out" / f"ideas_{name}.csv", index=False)
        df["idea"] = df.cfg.str.split().str[0]
        sel = (df.tr_win >= 60) & (df.tr_pf >= 1.25)
        ok = sel & (df.te_win >= 60) & (df.te_pf >= 1.5) & (df.all_pf >= 1.25)
        sys.stdout.write(f"\n{name}: cost+slip {cost:.3f}%; pass train {int(sel.sum())}, pass all {int(ok.sum())}\n")
        df["sel"], df["ok"], df["minpf"] = sel, ok, np.minimum(df.tr_pf, df.te_pf)
        g = df.groupby("idea").agg(cfgs=("cfg", "size"), pass_train=("sel", "sum"), pass_all=("ok", "sum"),
                                   best_min_pf=("minpf", "max"))
        sys.stdout.write(g.to_string() + "\n")
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 50):
            sys.stdout.write(df[ok].sort_values("te_pf", ascending=False).head(20).to_string(index=False) + "\n")
    with open(HERE / "out" / "ideas_trades.pkl", "wb") as f:
        pickle.dump(keep_trades, f)


if __name__ == "__main__":
    main()

"""Intraday idea search on NIFTY, BANKNIFTY and SENSEX (index spot, 5m, 2016-2026), flat by 15:15.

Families (at most one trade per day per config, except RSI):
  GAP     09:15 open vs previous close >= k ATR: fade or follow, entry d minutes after the open.
  ANCH    at a fixed time, the move since the 09:15 open >= k ATR: go with it or against it.
  SWEEP   a candle pokes past PDH/PDL by <= q ATR and closes back inside: fade it.
  ORB     first N minutes' range; first 5m close beyond it; stop other side or mid.
  STRETCH close stretched >= k ATR from the session's running mean price (no volume on an
          index, so a time-weighted mean): fade or follow.
  RSI     5m/15m RSI(2/3) pullback with optional SMA trend filter (intraday_search style).
ATR = mean daily high-low of the previous 14 days. Fills: market at the next 5m bar's open,
stop/target on later bars, a bar touching both is the stop, target needs a trade beyond it,
gap through the stop fills at the open. Cost in index points a round trip (COST_PTS), charged
as a percent of each trade's entry. Train 2016-2023, test 2024-2026.

Run:  uv run python backtesting/index_intraday/index_ideas.py NIFTY BANKNIFTY SENSEX
Output: out/<NAME>_ideas.csv, out/<NAME>_trades.pkl (trades of configs with train PF >= 1.1)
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
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "backtesting" / "gold_swing"))
import swing as S  # noqa: E402

DATA = REPO / "workspace/indicators/data/long2016"
FILES = {"NIFTY": "NIFTY_NSE_INDEX", "BANKNIFTY": "BANKNIFTY_NSE_INDEX", "SENSEX": "SENSEX_BSE_INDEX"}
COST_PTS = {"NIFTY": 3.0, "BANKNIFTY": 7.0, "SENSEX": 10.0}
TEST_START = np.datetime64("2024-01-01")
SQ_OFF = 915        # 15:15 in minutes of the day; exit at the close of the bar ending then
NAN = np.nan


def load(name: str) -> dict:
    d = pd.read_parquet(DATA / f"{FILES[name]}.parquet")
    d.index = pd.to_datetime(d.index)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    mod = d.index.hour * 60 + d.index.minute
    d = d[(mod >= 555) & (mod < SQ_OFF)]                         # 09:15 .. 15:10 bars
    idx = d.index
    uniq, day = np.unique(idx.normalize().to_numpy(), return_inverse=True)
    n = len(uniq)
    ds = np.searchsorted(day, np.arange(n))
    de = np.r_[ds[1:], len(day)]
    o, h, lo, c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    dh, dl, dc = np.maximum.reduceat(h, ds), np.minimum.reduceat(lo, ds), c[de - 1]
    full = pd.read_parquet(DATA / f"{FILES[name]}.parquet", columns=["close"])
    full.index = pd.to_datetime(full.index)
    if full.index.tz is not None:
        full.index = full.index.tz_localize(None)
    last_close = full["close"].groupby(full.index.normalize()).last()   # real 15:30 close
    pc = np.r_[NAN, last_close.reindex(pd.DatetimeIndex(uniq)).to_numpy()[:-1]]
    return {"name": name, "o": o, "h": h, "lo": lo, "c": c, "mod": np.asarray(mod[(mod >= 555) & (mod < SQ_OFF)]),
            "day": day, "ds": ds, "de": de, "dates": uniq, "n": n,
            "atr": pd.Series(dh - dl).rolling(14).mean().shift(1).to_numpy(),
            "pdh": np.r_[NAN, dh[:-1]], "pdl": np.r_[NAN, dl[:-1]], "pc": pc, "dc": dc,
            "key": day.astype(np.int64) * 1440 + np.asarray(mod[(mod >= 555) & (mod < SQ_OFF)])}


def at(D, minute):
    m = np.broadcast_to(np.asarray(minute, np.int64), (D["n"],))
    i = np.searchsorted(D["key"], np.arange(D["n"], dtype=np.int64) * 1440 + m)
    return np.where(i < D["de"], i, -1)


@nb.njit(cache=True)
def sim(o, h, lo, c, e, side, sp, tp, x, cost_pts):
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
        out[k] = (s * (ex - entry) - cost_pts) / entry * 100
    return out


def tgt_price(entry, side, sd, tg, ref=None):
    if tg == "none":
        return np.full(len(entry), NAN)
    if tg.startswith("R"):
        return entry + side * float(tg[1:]) * sd
    return ref


# ----------------------------------------------------------------------------- ideas
# Each yields: label, k (for neighbour checks, or None), days, e, side, stop distance, target array, x

def idea_gap(D):
    ds, a, gap = D["ds"], D["atr"], D["o"][D["ds"]] - D["pc"]
    last = D["de"] - 1
    for dly, ex in itertools.product((5, 15, 30), (660, 780, "close")):
        e_all = at(D, 555 + dly)
        x_all = last if ex == "close" else np.minimum(np.where(at(D, ex) > 0, at(D, ex) - 1, last), last)
        for mode, s, tg in itertools.product(("fade", "follow"), (0.2, 0.35, 0.5),
                                             ("R0.5", "R1", "R1.5", "R2", "none", "fill")):
            if tg == "fill" and mode == "follow":
                continue
            for k in (0.1, 0.2, 0.3, 0.5):
                days = np.flatnonzero((np.abs(gap) >= k * a) & (e_all > ds) & (x_all >= e_all) & ~np.isnan(a))
                e = e_all[days]
                side = np.sign(gap[days]) * (-1 if mode == "fade" else 1)
                sd = s * a[days]
                ent = D["o"][e]
                tp = tgt_price(ent, side, sd, tg, D["pc"][days])
                ok = side != 0
                if tg == "fill":
                    ok &= side * (tp - ent) > 0
                yield f"GAP {mode} d{dly} s{s} {tg} x{ex}", k, days[ok], e[ok], side[ok], sd[ok], tp[ok], x_all[days][ok]


ANCHORS = (615, 645, 675, 720, 780, 825, 855, 885)   # 10:15 10:45 11:15 12:00 13:00 13:45 14:15 14:45


def idea_anch(D):
    o0, a, last = D["o"][D["ds"]], D["atr"], D["de"] - 1
    for an in ANCHORS:
        t = at(D, an)
        base = np.flatnonzero((t > D["ds"]) & ~np.isnan(a))
        e0 = t[base]
        mv0 = D["c"][e0 - 1] - o0[base]
        xh = {h: at(D, an + h)[base] for h in (30, 60, 120)}
        for mode, s, tg, hold in itertools.product(("with", "against"), (0.2, 0.3, 0.5), ("R0.5", "R1", "R2", "none"),
                                                   (30, 60, 120, "close")):
            if hold == "close":
                x0 = last[base]
            else:
                x0 = np.minimum(np.where(xh[hold] > 0, xh[hold] - 1, last[base]), last[base])
            for k in (0.2, 0.3, 0.4, 0.5, 0.7):
                ok = (np.abs(mv0) >= k * a[base]) & (x0 >= e0)
                days, e = base[ok], e0[ok]
                side = np.sign(mv0[ok]) * (1 if mode == "with" else -1)
                sd = s * a[days]
                tp = tgt_price(D["o"][e], side, sd, tg)
                yield f"ANCH {an // 60:02d}{an % 60:02d} {mode} s{s} {tg} h{hold}", k, days, e, side, sd, tp, x0[ok]


@nb.njit(cache=True)
def _sweep(h, lo, c, o, ds, de, mod, pdh, pdl, atr, tf, w0, w1, q):
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    ext = np.full(n, np.nan)
    for k in range(n):
        if pdh[k] != pdh[k] or atr[k] != atr[k] or not (pdl[k] < o[ds[k]] < pdh[k]):
            continue
        i = ds[k]
        while i < de[k]:
            j = min(i + tf, de[k]) - 1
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
                break
            i = j + 1
    return e, side, ext


WIN = {"AM": (555, 720), "PM": (720, 900), "ALL": (555, 900)}


def idea_sweep(D):
    a = D["atr"]
    for tf, w, b, tg in itertools.product((1, 3), WIN, (0.03, 0.1), ("R0.5", "R1", "R1.5", "R2", "mid")):
        for q in (0.05, 0.1, 0.2):
            e, side, ext = _sweep(D["h"], D["lo"], D["c"], D["o"], D["ds"], D["de"], D["mod"], D["pdh"], D["pdl"],
                                  a, tf, WIN[w][0], WIN[w][1], q)
            days = np.flatnonzero(e >= 0)
            e, side, ext = e[days], side[days], ext[days]
            sp = ext - side * b * a[days]
            ent = D["o"][e]
            sd = side * (ent - sp)
            tp = tgt_price(ent, side, sd, tg, (D["pdh"][days] + D["pdl"][days]) / 2)
            ok = (sd > 0) & ((tg != "mid") | (side * (tp - ent) > 0))
            yield f"SWEEP tf{tf * 5} {w} b{b} {tg}", q, days[ok], e[ok], side[ok], sd[ok], tp[ok], D["de"][days][ok] - 1


def idea_orb(D):
    for N, stop, tg, cut in itertools.product((15, 30, 60), ("other", "mid"),
                                              ("R0.5", "R0.75", "R1", "R1.5", "R2", "R3", "none"), (660, 780, 870)):
        dd, es, sides, sds, xs = [], [], [], [], []
        r1 = at(D, 555 + N)
        for d in np.flatnonzero(r1 > D["ds"]):
            i0, i1, last = D["ds"][d], r1[d], D["de"][d] - 1
            hi, lo_ = D["h"][i0:i1].max(), D["lo"][i0:i1].min()
            br = np.flatnonzero(((D["c"][i1:last] > hi) | (D["c"][i1:last] < lo_)) & (D["mod"][i1:last] < cut))
            if not len(br):
                continue
            j = i1 + br[0]
            s_ = 1.0 if D["c"][j] > hi else -1.0
            spx = (lo_ if s_ > 0 else hi) if stop == "other" else (hi + lo_) / 2
            sd = s_ * (D["o"][j + 1] - spx)
            if sd <= 0:
                continue
            dd.append(d)
            es.append(j + 1)
            sides.append(s_)
            sds.append(sd)
            xs.append(last)
        e, side, sd = np.array(es, int), np.array(sides), np.array(sds)
        yield f"ORB N{N} {stop} {tg} cut{cut}", None, np.array(dd, int), e, side, sd, \
            tgt_price(D["o"][e], side, sd, tg), np.array(xs, int)


@nb.njit(cache=True)
def _stretch(c, ds, de, mod, atr, k, w0, w1):
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    mean = np.full(n, np.nan)
    for d in range(n):
        if atr[d] != atr[d]:
            continue
        s = 0.0
        for i in range(ds[d], de[d] - 1):
            s += c[i]
            m = s / (i - ds[d] + 1)
            if mod[i] >= w0 and mod[i] < w1 and i - ds[d] >= 6 and abs(c[i] - m) >= k * atr[d]:
                e[d], side[d], mean[d] = i + 1, -np.sign(c[i] - m), m
                break
    return e, side, mean


def idea_stretch(D):
    a = D["atr"]
    for w, mode, s, tg in itertools.product(WIN, ("fade", "follow"), (0.2, 0.4), ("mean", "half", "R1", "R2")):
        if mode == "follow" and tg in ("mean", "half"):
            continue
        for k in (0.3, 0.5, 0.7, 1.0):
            e, side, mean = _stretch(D["c"], D["ds"], D["de"], D["mod"], a, k, WIN[w][0], WIN[w][1])
            days = np.flatnonzero(e >= 0)
            e, side, mean = e[days], side[days], mean[days]
            if mode == "follow":
                side = -side
            ent, sd = D["o"][e], s * a[days]
            tp = {"mean": mean, "half": (ent + mean) / 2}.get(tg) if tg in ("mean", "half") else \
                tgt_price(ent, side, sd, tg)
            ok = np.isnan(tp) | (side * (tp - ent) > 0)
            yield f"STRETCH {w} {mode} s{s} {tg}", k, days[ok], e[ok], side[ok], sd[ok], tp[ok], D["de"][days][ok] - 1


IDEAS = (idea_gap, idea_anch, idea_sweep, idea_orb, idea_stretch)


def rsi_family(D):
    """RSI pullback, intraday, via swing.sim on 5m/15m bars; yields label, k, dates, pnl%."""
    for tf in (5, 15):
        if tf == 5:
            o, h, lo, c = D["o"], D["h"], D["lo"], D["c"]
            day = D["day"]
        else:
            g = (D["key"] // tf).astype(np.int64)
            _, st = np.unique(g, return_index=True)
            en = np.r_[st[1:], len(g)]
            o = D["o"][st]
            h = np.maximum.reduceat(D["h"], st)
            lo = np.minimum.reduceat(D["lo"], st)
            c = D["c"][en - 1]
            day = D["day"][st]
        last = np.r_[day[1:] != day[:-1], True]
        pre = np.r_[last[1:], False]
        last2 = last | pre
        a = S.atr(h, lo, c)
        smas = {n: S.sma(c, n) for n in (20, 50)}
        for T, rn, ex, mb, sk, dirs in itertools.product((0, 20, 50), (2, 3), ("rsi50", "rsi60", "rsi70"), (6, 12, 24),
                                                         (0.0, 1.5), ("L", "S", "LS")):
            r = S.rsi(c, rn)
            up = c > smas[T] if T else np.ones(len(c), bool)
            dn = c < smas[T] if T else np.ones(len(c), bool)
            lvl = int(ex[3:])
            for x in (5, 10, 15, 20):
                el = up & (r < x) & ~last2 & (dirs != "S")
                es = dn & (r > 100 - x) & ~last2 & (dirs != "L")
                p, ei = S.sim(o, h, lo, c, a, el, es, (r > lvl) | pre, (r < 100 - lvl) | pre, 0.0, sk, 0.0, mb, 0.0)
                p = p - COST_PTS[D["name"]] / o[ei] * 100
                yield f"RSI tf{tf} T{T} r{rn} {ex} m{mb} s{sk} {dirs}", x, D["dates"][day[ei]], p


def add(ctx, label, k, dates, p):
    """Score one config on train / test; keep its trades if train PF >= 1.1."""
    te = dates >= TEST_START
    a_, b_ = p[~te], p[te]
    if len(a_) < 50:
        return
    ctx["rows"].append({"name": ctx["name"], "cfg": label, "k": k, "tr_n": len(a_), "tr_win": (a_ > 0).mean() * 100,
                        "tr_pf": pf(a_), "tr_tpw": len(a_) / ctx["wk_tr"], "te_n": len(b_),
                        "te_win": (b_ > 0).mean() * 100 if len(b_) else NAN, "te_pf": pf(b_) if len(b_) else NAN,
                        "te_tpw": len(b_) / ctx["wk_te"], "all_pf": pf(p), "avg": p.mean()})
    if pf(a_) >= 1.1:
        ctx["keep"][(label, k)] = (dates, p)


def pf(p):
    gl = -p[p < 0].sum()
    return p[p > 0].sum() / gl if gl > 0 else np.inf


def main() -> None:
    (HERE / "out").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        D = load(name)
        te_day = D["dates"] >= TEST_START
        wk_tr, wk_te = (~te_day).sum() / 5, te_day.sum() / 5
        rows, keep = [], {}
        ctx = {"name": name, "rows": rows, "keep": keep, "wk_tr": wk_tr, "wk_te": wk_te}

        for idea in IDEAS:
            for label, k, days, e, side, sd, tp, x in idea(D):
                if len(e) < 50:
                    continue
                side = side.astype(float)
                sp = D["o"][e] - side * sd
                p = sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side, sp, np.asarray(tp, float),
                        x.astype(np.int64), COST_PTS[name])
                add(ctx, label, k, D["dates"][days], p)
            sys.stdout.write(f"{name} {idea.__name__}: {len(rows)} rows\n")
            sys.stdout.flush()
        for label, k, dates, p in rsi_family(D):
            add(ctx, label, k, dates, p)
        sys.stdout.write(f"{name} rsi: {len(rows)} rows, {len(keep)} kept\n")
        sys.stdout.flush()
        pd.DataFrame(rows).to_csv(HERE / "out" / f"{name}_ideas.csv", index=False)
        with open(HERE / "out" / f"{name}_trades.pkl", "wb") as f:
            pickle.dump(keep, f)


if __name__ == "__main__":
    main()

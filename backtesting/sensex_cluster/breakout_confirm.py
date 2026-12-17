"""SENSEX cluster: is there a better breakout confirmation than the 2x ADR filter? (user, 2026-12-17)

About 80 popular confirmations at textbook settings, read on the 5m breakout candle: momentum (MACD, RSI,
Stochastic, CCI, ROC), trend (ADX/DI, Supertrend, EMAs, Ichimoku), channels (Donchian, Bollinger, Keltner,
opening range, previous day), volatility, volume of the 50 NIFTY stocks, and market internals (stocks above
VWAP, up-volume, TRIN, NIFTY / BANKNIFTY breaking out too). Each is run INSTEAD of the ADR filter and ON TOP of it.

Every other live rule is unchanged, 1 lot, 10 pts cost, Rs = points x 20. Skipped breakouts free the day's
trade slot. Rules are ranked on 2016-10..2022-12 and checked on 2023-01..2026-12. "rand%" = share of random
filters that keep the same share of breakouts and still end with a lower 10y PF (50 = no better than luck).
Today's NIFTY 50 list is used for every year, for ADR and the other stock-based rules alike.

Run: uv run python backtesting/sensex_cluster/breakout_confirm.py
"""

import itertools
import math
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ma_slope_filter as M
import numpy as np
import pandas as pd

C, ra, LOT = M.C, M.C.ra, M.LOT
SPLIT, Y2 = M.SPLIT, M.Y2


# ---------------------------------------------------------------- exact fast replay

class Book:
    """Every breakout the live rules could take (VIX on, breadth off), with its trade, walked day by day."""

    def __init__(self):
        M.prepare()
        self.bars, vix = M.D["bars"], M.D["vix"]
        self.live = live = ra.load(ra.scripts("sensex_cluster_breakout_"), "sx_live_fut")
        live.log = lambda *_a, **_k: None
        M.GATE.update(fn=None, breadth=True)
        ra.load(ra.scripts("sensex_cluster_breakout_"), "sx_live_fut")
        b = self.bars
        pc = b.close.shift(1)
        tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1)
        self.atr = tr.ewm(alpha=1 / live.ATR_PERIOD, adjust=False).mean().to_numpy()
        self.vix = vix.reindex(b.index).ffill(limit=12).to_numpy()
        self.next, self.days, self.trades = {}, [], {}
        n0 = len(M._scan)
        day = np.array(b.index.date)
        edges = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(day)]
        for i0, i1 in itertools.pairwise(edges):
            if day[i0] < C.FIRST:
                continue
            self.days.append((day[i0], i0))
            todo = [0]
            while todo:
                s = todo.pop()
                if (i0, s) in self.next:
                    continue
                self.next[i0, s] = c = self._signals(i0, i1, s)
                todo += [self.trades[x][1] for x in c]
        if len(M._scan) > n0:
            M.CACHE.write_bytes(pickle.dumps(M._scan))

    def _signals(self, i0, i1, start):
        live, fr, out = self.live, self.bars.iloc[i0:i1], []
        for k in range(start, i1 - i0):
            close_t = (fr.index[k] + pd.Timedelta(minutes=5)).time()
            if close_t >= live.SQUARE_OFF or close_t > live.NO_NEW_ENTRY_AFTER:
                break
            i = i0 + k
            v, a = self.vix[i], self.atr[i]
            if not v > live.BOOK_VIX_MIN["boxatr"] or not (math.isfinite(a) and a > 0):
                continue
            frame = fr.iloc[: k + 1]
            sig, _ = live.scan(frame, start)
            if not sig or close_t < live.NO_NEW_ENTRY_BEFORE:
                continue
            lng = sig["direction"] == "long"
            hi, lo = fr.high.iloc[k], fr.low.iloc[k]
            dp, mv = live.day_position(frame, lng), live.prior_move_pct(frame, lng)
            if sig["high"] - sig["low"] > live.BOOK_BOX_ATR_MAX["boxatr"] * a or hi - lo < live.MIN_BAR_ATR * a \
                    or dp is None or dp < live.MIN_DAY_POSITION or mv is None or mv >= live.MAX_PRIOR_MOVE_PCT:
                continue
            stop = live.initial_index_stop(fr.close.iloc[k], sig["low"], sig["high"], a, lng)
            key = (i, lng, round(stop, 4))
            if key not in self.trades:
                self.trades[key] = self._trade(fr, k, lng, stop, a, sig)
            if self.trades[key]:
                out.append(key)
        return out

    def _trade(self, fr, k, lng, stop, a, sig):
        """(points after cost, bar a new cluster may start on, box height / ATR, distance past the box / ATR)."""
        live, sgn = self.live, 1 if lng else -1
        o, h, lo, c = (fr[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        entry = c[k]
        if (entry - stop) * sgn <= 0:
            return None
        legs = live.initial_legs(stop, 1)
        assert len(legs) == 1
        pos = {"direction": sig["direction"], "entry": entry, "stop": stop, "atr": a, "mfe": 0.0, "legs": legs}
        live.sync_position(pos)
        px = j = None
        for j in range(k + 1, len(fr)):
            t = (fr.index[j] + pd.Timedelta(minutes=5)).time()
            if t > live.SQUARE_OFF:
                px = o[j]
                break
            s = pos["stop"]
            if (lo[j] <= s) if lng else (h[j] >= s):
                px = min(o[j], s) if lng else max(o[j], s)
                break
            pos["mfe"] = max(pos["mfe"], (h[j] - entry) if lng else (entry - lo[j]))
            live.advance_legs("bt", pos)
            if t == live.SQUARE_OFF:
                px = c[j]
                break
        if px is None:
            j, px = len(fr) - 1, c[-1]
        edge = sig["high"] if lng else sig["low"]
        return sgn * (px - entry) - live.COST_PTS, j + 1, (sig["high"] - sig["low"]) / a, sgn * (entry - edge) / a

    def run(self, ok):
        """Trades when ok(i, long) decides each breakout. DataFrame date, i, lng, rs."""
        rows = []
        for d, i0 in self.days:
            s, n = 0, 0
            while n < self.live.MAX_TRADES_PER_DAY:
                key = next((x for x in self.next[i0, s] if ok(x)), None)
                if key is None:
                    break
                p, s, *_ = self.trades[key]
                rows.append((d, key[0], key[1], p * LOT))
                n += 1
                if (i0, s) not in self.next:
                    break
        return pd.DataFrame(rows, columns=["date", "i", "lng", "rs"])


# ---------------------------------------------------------------- indicators

def wilder(x, n):
    return x.ewm(alpha=1 / n, adjust=False).mean()


def panel(idx):
    """Closes, highs, lows and volumes of the 50 stocks on the SENSEX bars."""
    out = {k: [] for k in ("high", "low", "close", "volume", "prev")}
    days = pd.Series(np.array(idx.date))
    for s in M._memo["sx_live_fut"].BREADTH_CONSTITUENTS:
        p = ra.LONG / f"{ra.FIXUP.get(s, s)}_NSE.parquet"
        if p.is_file():
            f = ra.read5(p.stem)
            last = f["close"].groupby(f.index.date).last().shift(1)     # as ra.breadth_frame: the stock's own last bar
            f = f.reindex(idx)
            f["prev"] = days.map(last).to_numpy(float)
            for k, v in out.items():
                v.append(f[k].to_numpy(np.float64))
    return {k: pd.DataFrame(np.array(v).T, index=idx) for k, v in out.items()}


def rules(bk):
    """{name: (ok for a long, ok for a short)} as boolean arrays on the SENSEX bars."""
    b = bk.bars
    o, h, lo, c, idx = b.open, b.high, b.low, b.close, b.index
    dk = np.array(idx.date)
    day = pd.Series(dk, index=idx)
    R = {}

    def add(name, up, dn):
        R[name] = (np.asarray(up, bool), np.asarray(dn, bool))

    def osc(name, x, mid, d):
        add(name, x >= mid + d, x <= mid - d)

    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()  # noqa: E731
    tr = pd.concat([h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = wilder(tr, 14)
    # momentum
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    add("MACD above signal", hist > 0, hist < 0)
    add("MACD above zero", macd > 0, macd < 0)
    add("MACD above signal and zero", (macd > 0) & (hist > 0), (macd < 0) & (hist < 0))
    add("MACD histogram rising", hist > hist.shift(1), hist < hist.shift(1))
    dc = c.diff()
    rsi = 100 - 100 / (1 + wilder(dc.clip(lower=0), 14) / wilder(-dc.clip(upper=0), 14))
    osc("RSI14 past 50", rsi, 50, 0)
    osc("RSI14 past 60/40", rsi, 50, 10)
    add("RSI14 not overbought 70/30", rsi < 70, rsi > 30)
    osc("RSI14 past 70/30", rsi, 50, 20)
    hh, ll = h.rolling(14).max(), lo.rolling(14).min()
    k = (100 * (c - ll) / (hh - ll)).rolling(3).mean()
    dd = k.rolling(3).mean()
    add("Stoch 14,3,3 K above D", k > dd, k < dd)
    osc("Stoch K past 50", k, 50, 0)
    osc("Stoch K past 80/20", k, 50, 30)
    add("Stoch K not overbought 80/20", k < 80, k > 20)
    tp = (h + lo + c) / 3
    mad = (tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    cci = (tp - tp.rolling(20).mean()) / (0.015 * mad)
    osc("CCI20 past 100", cci, 0, 100)
    osc("ROC12 with trade", c.diff(12), 0, 0)
    # trend
    up, dn = h.diff(), -lo.diff()
    pdm, ndm = wilder(up.where((up > dn) & (up > 0), 0.0), 14), wilder(dn.where((dn > up) & (dn > 0), 0.0), 14)
    adx = wilder(100 * (pdm - ndm).abs() / (pdm + ndm), 14)
    add("DI with trade", pdm > ndm, ndm > pdm)
    add("ADX14 above 20", adx > 20, adx > 20)
    add("ADX14 above 25", adx > 25, adx > 25)
    add("ADX14 above 25 and DI with trade", (adx > 25) & (pdm > ndm), (adx > 25) & (ndm > pdm))
    add("ADX14 rising", adx > adx.shift(3), adx > adx.shift(3))
    add("ADX14 below 20 (quiet)", adx < 20, adx < 20)
    st = supertrend(h, lo, c, wilder(tr, 10), 3.0)
    add("Supertrend 10,3", st > 0, st < 0)
    add("EMA9 past EMA21", ema(c, 9) > ema(c, 21), ema(c, 9) < ema(c, 21))
    add("Close past EMA50", c > ema(c, 50), c < ema(c, 50))
    add("Close past EMA200", c > ema(c, 200), c < ema(c, 200))
    mid = lambda n: (h.rolling(n).max() + lo.rolling(n).min()) / 2  # noqa: E731
    a1, a2 = ((mid(9) + mid(26)) / 2).shift(26), mid(52).shift(26)
    add("Ichimoku past cloud", c > np.maximum(a1, a2), c < np.minimum(a1, a2))
    ag = lambda x: x.rolling(26).apply(np.argmax, raw=True) / 25  # noqa: E731
    add("Aroon25 with trade", ag(h) > ag(-lo), ag(-lo) > ag(h))
    dclose, dhigh, dlow = c.groupby(dk).last(), h.groupby(dk).max(), lo.groupby(dk).min()
    prev = lambda s: day.map(s.shift(1)).astype(float)  # noqa: E731
    e20 = prev(ema(dclose, 20))
    add("Past daily EMA20", c > e20, c < e20)
    # channels
    for n in (20, 55):
        add(f"Donchian {n} break", c > h.rolling(n).max().shift(1), c < lo.rolling(n).min().shift(1))
    ma, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    add("Close outside Bollinger 20,2", c > ma + 2 * sd, c < ma - 2 * sd)
    bw = sd / ma
    sq = (bw.shift(1) <= bw.rolling(125).quantile(0.25).shift(1))
    add("Bollinger squeeze before", sq, sq)
    ex = bw > bw.shift(1)
    add("Bollinger bands widening", ex, ex)
    ke = ema(c, 20)
    add("Close outside Keltner 20,1.5", c > ke + 1.5 * atr, c < ke - 1.5 * atr)
    ttm = (2 * sd < 1.5 * atr).astype(float).rolling(6).max().shift(1) > 0
    add("TTM squeeze in last 6 candles", ttm, ttm)
    pdh, pdl, pdc = prev(dhigh), prev(dlow), prev(dclose)
    add("Past previous day high/low", c > pdh, c < pdl)
    add("Past previous close", c > pdc, c < pdc)
    dop = day.map(o.groupby(dk).first()).astype(float)
    add("Past today's open", c > dop, c < dop)
    runh, runl = h.groupby(dk).cummax(), lo.groupby(dk).cummin()
    nth = pd.Series(1, index=idx).groupby(dk).cumsum()
    bef = lambda x: x.groupby(dk).shift(1)  # noqa: E731
    add("Close at a new day high/low", c > bef(runh), c < bef(runl))
    orh, orl = (day.map(x.where(nth <= 6).groupby(dk).agg(f)).astype(float) for x, f in ((h, "max"), (lo, "min")))
    add("Past 30 min opening range", (nth > 6) & (c > orh), (nth > 6) & (c < orl))
    # volatility and candle quality
    v5 = tr.rolling(5).mean() > tr.rolling(20).mean()
    add("ATR5 above ATR20", v5, v5)
    ci = 100 * np.log10(tr.rolling(14).sum() / (h.rolling(14).max() - lo.rolling(14).min())) / np.log10(14)
    add("Choppiness14 below 50", ci < 50, ci < 50)
    er = c.diff(10).abs() / dc.abs().rolling(10).sum()
    add("Efficiency ratio10 above 0.3", er > 0.3, er > 0.3)
    drng = dhigh - dlow
    nr7 = prev((drng == drng.rolling(7).min()).astype(float)) > 0
    add("Previous day NR7", nr7, nr7)
    adr14 = prev(drng.rolling(14).mean())
    for x in (0.5, 0.75):
        z = (runh - runl) < x * adr14
        add(f"Day range under {x:g} of 14 day average", z, z)
    rg = h - lo
    add("Closes in the outer 30% of the candle", (c - lo) >= 0.7 * rg, (h - c) >= 0.7 * rg)
    add("Candle body over 60%", (c - o) > 0.6 * rg, (o - c) > 0.6 * rg)
    add("Breakout candle over 1.5 ATR", rg > 1.5 * atr, rg > 1.5 * atr)
    vx = pd.Series(bk.vix, index=idx)
    vpc = prev(vx.groupby(dk).last())
    add("VIX falling for long, rising for short", vx < vpc, vx > vpc)
    add("VIX above previous close", vx > vpc, vx > vpc)
    r3 = vx > vx.shift(6)
    add("VIX rising over 30 min", r3, r3)
    # volume and internals of the 50 stocks
    P = panel(idx)
    vol = P["volume"].sum(axis=1)
    tod = np.asarray(idx.hour * 60 + idx.minute)
    todavg = vol.groupby(tod).transform(lambda x: x.rolling(10).mean().shift(1))
    cum = vol.groupby(dk).cumsum()
    cumavg = cum.groupby(tod).transform(lambda x: x.rolling(10).mean().shift(1))
    for lab, q in (("Volume 1.5x the last 20 candles", vol > 1.5 * vol.rolling(20).mean().shift(1)),
                   ("Volume 1.2x same time of day", vol > 1.2 * todavg), ("Volume 1.5x same time of day", vol > 1.5 * todavg),
                   ("Volume 2x same time of day", vol > 2 * todavg), ("Day volume 1.2x normal so far", cum > 1.2 * cumavg),
                   ("Volume above the last 4 candles", vol > vol.rolling(4).max().shift(1))):
        add(lab, q, q)
    obv = (np.sign(dc.fillna(0)) * vol).cumsum()
    add("OBV past its 20 average", obv > obv.rolling(20).mean(), obv < obv.rolling(20).mean())
    mf = tp * vol
    pos = mf.where(tp.diff() > 0, 0.0).rolling(14).sum()
    osc("MFI14 past 50", 100 * pos / mf.rolling(14).sum(), 50, 0)
    vwap = mf.groupby(dk).cumsum() / cum
    add("Past VWAP", c > vwap, c < vwap)
    sc, sv = P["close"], P["volume"]
    ok = sc.notna() & sv.notna()
    cnt = ok.sum(axis=1).where(lambda x: x >= 40)
    chg = sc.to_numpy() - P["prev"].to_numpy()
    adv, dec = (chg > 0).sum(axis=1), (chg < 0).sum(axis=1)
    cnt_a = np.isfinite(chg).sum(axis=1) >= 40
    ratio = (adv / np.maximum(dec, 1), dec / np.maximum(adv, 1))
    big = cnt_a & (np.maximum(adv, dec) / np.maximum(np.minimum(adv, dec), 1) >= 2)
    add("ADR 2x either way (LIVE)", big, big)
    for x in (1.0, 1.5, 2.0, 3.0):
        add(f"ADR {x:g}x with the trade", cnt_a & (ratio[0] >= x), cnt_a & (ratio[1] >= x))
    for x in (1.5, 3.0):
        z = cnt_a & (np.maximum(*ratio) >= x)
        add(f"ADR {x:g}x either way", z, z)
    net = pd.Series(adv - dec, index=idx)
    add("Breadth improving over 30 min", net > net.shift(6), net < net.shift(6))
    stp = (P["high"] + P["low"] + sc) / 3
    svw = (stp * sv).groupby(dk).cumsum() / sv.groupby(dk).cumsum()
    av, bv = (sc > svw).sum(axis=1) / cnt, (sc < svw).sum(axis=1) / cnt
    for x in (0.6, 0.7, 0.8):
        add(f"{x:.0%} of stocks past their VWAP", av >= x, bv >= x)
    d1 = sc.diff()
    uu, du = (d1 > 0).sum(axis=1) / cnt, (d1 < 0).sum(axis=1) / cnt
    for x in (0.7, 0.8):
        add(f"{x:.0%} of stocks move with the breakout candle", uu >= x, du >= x)
    nb = (sc > P["high"].rolling(20).max().shift(1)).sum(axis=1) / cnt
    nd = (sc < P["low"].rolling(20).min().shift(1)).sum(axis=1) / cnt
    for x in (0.2, 0.4):
        add(f"{x:.0%} of stocks break their own 20 candle range", nb >= x, nd >= x)
    val = (sv * sc).to_numpy()
    uvol = np.nansum(np.where(chg > 0, val, 0), axis=1)
    dvol = np.nansum(np.where(chg < 0, val, 0), axis=1)
    us = uvol / np.maximum(uvol + dvol, 1)
    add("60% of traded value in rising/falling stocks", cnt_a & (us >= 0.6), cnt_a & (us <= 0.4))
    sv_ = sv.to_numpy()
    av_, dv_ = (np.nansum(np.where(m, sv_, 0), axis=1) for m in (chg > 0, chg < 0))
    trin = (adv / np.maximum(dec, 1)) / np.maximum(av_ / np.maximum(dv_, 1), 1e-9)
    add("TRIN with the trade", cnt_a & (trin < 1), cnt_a & (trin > 1))
    n1, n2 = (C.spot_bars(x).reindex(idx) for x in ("NIFTY", "BANKNIFTY"))
    conf = {}
    for lab, x in (("NIFTY", n1), ("BANKNIFTY", n2)):
        conf[lab] = (x.close > x.high.rolling(4).max().shift(1), x.close < x.low.rolling(4).min().shift(1))
        add(f"{lab} breaks its last 4 candles too", *conf[lab])
        pcx = prev(x.close.groupby(dk).last())
        add(f"{lab} up/down on the day with the trade", x.close > pcx, x.close < pcx)
    add("NIFTY and BANKNIFTY both break out", conf["NIFTY"][0] & conf["BANKNIFTY"][0], conf["NIFTY"][1] & conf["BANKNIFTY"][1])
    return R


def supertrend(h, lo, c, atr, m):
    mid = ((h + lo) / 2).to_numpy()
    a, c = atr.to_numpy() * m, c.to_numpy()
    u, d, s = mid + a, mid - a, np.ones(len(c))
    for i in range(1, len(c)):
        u[i] = min(u[i], u[i - 1]) if c[i - 1] <= u[i - 1] else u[i]
        d[i] = max(d[i], d[i - 1]) if c[i - 1] >= d[i - 1] else d[i]
        s[i] = 1 if c[i] > u[i - 1] else -1 if c[i] < d[i - 1] else s[i - 1]
    return s


# ---------------------------------------------------------------- report

def stat(t):
    s = {w: M.stats(t.rs[m]) for w, m in (("all", t.date == t.date), ("tr", t.date < SPLIT), ("ck", t.date >= SPLIT), ("y2", t.date >= Y2))}
    return {f"{w}_{k}": v for w, x in s.items() for k, v in x.items()}


def show(df, n=None):
    cols = {"all_n": "n", "all_win": "win%", "all_pf": "PF", "all_rs": "net", "all_dd": "DD", "tr_pf": "PF16-22", "tr_rs": "net16-22",
            "ck_pf": "PF23+", "ck_rs": "net23+", "y2_n": "n2y", "y2_pf": "PF2y", "y2_rs": "net2y", "y2_dd": "DD2y"}
    z = df.rename(columns=cols)[[x for x in (*cols.values(), "rand%") if x in df.rename(columns=cols)]]
    print((z.head(n) if n else z).to_string())


def main():
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    bk = Book()
    print("breakouts", len(bk.trades))
    R = rules(bk)
    live = R["ADR 2x either way (LIVE)"]

    def ok(*rs):
        return lambda x: all(r[0 if x[1] else 1][x[0]] for r in rs)

    off, on = bk.run(lambda x: True), bk.run(ok(live))
    print("check against run_sensex: ADR on 827 / 315,272, off 1634 / 305,829 ->", len(on), round(on.rs.sum()), len(off), round(off.rs.sum()))
    for b, t in ((True, on), (False, off)):
        ref = M.job((b, "sma", (), 1, 0.0))[1]
        assert len(ref) == len(t) and abs(ref.rs.sum() - t.rs.sum()) < 1, "fast replay differs from run_sensex"

    rng = np.random.default_rng(7)
    keys = list(bk.trades)
    n_on = [x for x in keys if ok(live)(x)]
    luck = {}
    for lab, pool in (("instead", keys), ("on top", n_on)):
        for q in np.arange(0.1, 1.0, 0.1):
            pf = []
            for _ in range(300):
                keep = dict(zip(pool, rng.random(len(pool)) < q, strict=True))
                s = M.stats(bk.run(lambda x, keep=keep: keep.get(x, False)).rs)
                pf.append(s["pf"])
            luck[lab, round(q, 1)] = np.sort(pf)

    out = {}
    for lab, pool, extra in (("instead", keys, ()), ("on top", n_on, (live,))):
        rows = {}
        for name, r in R.items():
            f = ok(r, *extra)
            s = stat(bk.run(f))
            q = min(max(round(np.mean([ok(r)(x) for x in pool]), 1), 0.1), 0.9)
            s["rand%"] = round(100 * np.searchsorted(luck[lab, round(q, 1)], s["all_pf"]) / 300)
            rows[name] = s
        out[lab] = T = pd.DataFrame(rows).T.sort_values("tr_pf", ascending=False)
        ref = pd.DataFrame({"LIVE: ADR 2x": stat(on), "no ADR": stat(off)}).T
        print(f"\n===== {lab.upper()} {'of' if lab == 'instead' else 'of the'} ADR, {len(T)} rules, sorted by 2016-22 PF")
        show(ref)
        show(T)
        L = ref.loc["LIVE: ADR 2x"]
        w = T[(T.tr_pf > L.tr_pf) & (T.ck_pf > L.ck_pf) & (T.tr_n >= 100)]
        print(f"better PF than live in BOTH periods (100+ trades in 2016-22): {len(w)}")
        show(w)
        w = T[(T.tr_rs > L.tr_rs) & (T.ck_rs > L.ck_rs)]
        print(f"more money than live in BOTH periods: {len(w)}")
        show(w)
    for lab in out:
        out[lab].to_csv(Path(__file__).with_name(f"breakout_confirm_{lab.replace(' ', '_')}.csv"))

    print("\n===== PAIRS of the 12 best single rules by 2016-22 PF (150+ trades there), instead of ADR")
    T = out["instead"]
    top = [x for x in T.index if T.tr_n[x] >= 150 and T.all_n[x] < 0.97 * len(off)][:12]
    print("pool:", top)
    Q = pd.DataFrame({f"{a} + {b}": stat(bk.run(ok(R[a], R[b]))) for a, b in itertools.combinations(top, 2)}).T
    show(Q[Q.tr_n >= 100].sort_values("tr_pf", ascending=False), 15)


if __name__ == "__main__":
    main()

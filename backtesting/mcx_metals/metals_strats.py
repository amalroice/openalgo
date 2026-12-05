"""Our live strategies' CORE rules on MCX GOLD and SILVER futures (research, 2026-12-04).

No market filters (user, 2026-12-04): India VIX and NIFTY breadth (ADR) gates are OFF.
Every other rule is read from the live script in strategies/scripts/ (config constants and,
where pure, the functions themselves):

  NIFTY 2-candle   engines.nifty() (two candles clear of VWAP and SMA45, same colour,
                   slope, close past line, signal-bar cap, candle-1 stop, BE+40 lock 15,
                   candle push, EMA21 runner), VWAP from the futures' real volume.
  SENSEX cluster   live scan(), box <= 3 ATR, bar >= 0.743 ATR, day position, 0.6% moved
                   rule, initial_index_stop(), advance_legs() (0.4%/0.1% trail, 1 lot).
  BANKNIFTY CPR    live replay() on the previous MCX session's high/low/close.
  BNF 1m cluster   live scan() / gates / position rules on 1m bars (fast single-pass scan,
                   checked against the script's scan()).

Prices: each day's bars are multiplied by REF / (mean of the previous 20 daily closes), so
the NIFTY script's point thresholds mean the same % of price as on NIFTY (~25,700). The
other three are percent/ATR based, so the scaling does not change them.

Sessions (MCX trades 09:00..23:30, 23:55 in US winter):
  IN   the live script's own times (Indian equity hours)
  EVE  entries 17:30..22:00, square-off 23:00 (US session overlap)
  ALL  entries 09:30..22:00, square-off 23:00

Cost: 0.025% of price a round trip (futures: CTT, exchange fees, brokerage, ~1 tick slip).
Results are in % of price (net points / REF x 100) and R.

Run: uv run python backtesting/mcx_metals/metals_strats.py
"""

from __future__ import annotations

import dataclasses
import math
import sys
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backtesting/robustness"))
sys.path.insert(0, str(ROOT / "backtesting/yearly_nov"))
import engines  # noqa: E402
import run_all as ra  # noqa: E402

DATA = ROOT / "workspace/indicators/data/mcx"
OUT = Path(__file__).resolve().parent / "out"
IST = "Asia/Kolkata"
REF = 25700.0
COST_PCT = 0.00025
COST = COST_PCT * REF
END = pd.Timestamp("2026-12-03").date()
# --vol: compress each day's moves by k = IDX_BAR_PCT / (metal's 5m bar range %, median of
# the 60 previous kept days), so the rules see index-like volatility; cost shrinks by k too.
VOL_MATCH = False
IDX_BAR_PCT = 0.08  # NIFTY 0.078, SENSEX 0.076, BANKNIFTY 0.098 (median 5m bar range %, 2025-26)  # today's (expiry-day) bars are partial
WINDOWS = {
    "IN": None,
    "EVE": (dtime(17, 30), dtime(22, 0), dtime(23, 0)),
    "ALL": (dtime(9, 30), dtime(22, 0), dtime(23, 0)),
}


def silent(mod):
    mod.log = lambda *_a, **_k: None
    return mod


# ----------------------------------------------------------------------------- data
def day_table(name: str) -> pd.DataFrame:
    """Per-day keep flag and contract segment, from the 5m file.

    Angel's stitched series stays on the EXPIRING contract through its thin last days
    (tender period), then jumps to the next one. A live trader holds the next month on
    those days, so a day is dropped when its volume is < 20% of the median of the 20
    previous days (past data only). A new segment (new contract, or a hole in the data)
    starts after any dropped day or a gap of more than 4 calendar days; nothing that
    spans days (SMA, ATR, previous-day CPR) is carried across a segment boundary.
    """
    d = pd.read_parquet(DATA / f"{name}_5m.parquet").sort_index()
    d = d[~d.index.duplicated(keep="last")]
    d.index = pd.to_datetime(d.index).tz_convert(IST)
    d = d[d.index.dayofweek < 5]
    d["bar_pct"] = (d["high"] - d["low"]) / d["close"] * 100
    g = d.groupby(d.index.date).agg(close=("close", "last"), vol=("volume", "sum"),
                                    n=("close", "size"), bar_pct=("bar_pct", "median"))
    g.index = pd.to_datetime(g.index)
    med = g["vol"].rolling(20, min_periods=5).median().shift(1)
    g["keep"] = ~(g["vol"] < 0.2 * med) & (g["n"] >= 60)
    seg, cur, last_kept, dropped = [], 0, None, False
    for day, keep in g["keep"].items():
        if not keep:
            dropped = True
            seg.append(-1)
            continue
        if last_kept is not None and (dropped or (day - last_kept).days > 4):
            cur += 1
        seg.append(cur)
        last_kept, dropped = day, False
    g["seg"] = seg
    k = g[g["keep"]]
    # scale from the 20 previous KEPT closes only
    g["fac"] = (REF / k["close"].rolling(20, min_periods=5).mean().shift(1)).reindex(g.index)
    vol = k["bar_pct"].rolling(60, min_periods=20).median().shift(1)
    g["k"] = (IDX_BAR_PCT / vol).clip(0.25, 2.0).reindex(g.index) if VOL_MATCH else 1.0
    return g


def load(name: str, interval: str = "5m") -> pd.DataFrame:
    d = pd.read_parquet(DATA / f"{name}_{interval}.parquet").sort_index()
    d = d[~d.index.duplicated(keep="last")]
    d.index = pd.to_datetime(d.index)
    if d.index.tz is None:
        d.index = d.index.tz_localize(IST)
    d.index = d.index.tz_convert(IST)
    d = d[d.index.dayofweek < 5][["open", "high", "low", "close", "volume"]].astype(float)
    g = day_table(name)
    day = pd.to_datetime(pd.Index(d.index.date))
    d["seg"] = g["seg"].reindex(day).to_numpy()
    d["fac"] = g["fac"].reindex(day).to_numpy(float)
    d["k"] = g["k"].reindex(day).to_numpy(float) if VOL_MATCH else 1.0
    d = d[(d["seg"] >= 0) & np.isfinite(d["fac"]) & np.isfinite(d["k"])]
    for c in ("high", "low", "close"):
        d["raw_" + c] = d[c]
    px = ["open", "high", "low", "close"]
    if VOL_MATCH:  # P' = REF * (P / ref) ** k, ref = REF / fac
        d[px] = REF * np.exp(np.log(d[px].mul(d["fac"], axis=0) / REF).mul(d["k"], axis=0))
    else:
        d[px] = d[px].mul(d["fac"], axis=0)
    return d[pd.Index(d.index.date) <= END]


def to_space(price: float, fac: float, k: float) -> float:
    """A real price in a day's scaled (and, with --vol, compressed) space."""
    return REF * math.exp(k * math.log(price * fac / REF))


def finish(t: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Cost each trade at COST_PCT of the real price: COST x k in the compressed space."""
    if t.empty:
        return t
    assert (t["lots"] == 1).all()
    kday = bars.groupby(bars.index.date)["k"].first()
    k = pd.to_datetime(t["entry_time"]).dt.tz_convert(IST).dt.date.map(kday).to_numpy(float)
    t["net"] = t["gross"] - COST * k * t["lots"]
    t["R"] = t["net"] / t["risk"]
    return t


def seg_atr(b: pd.DataFrame, period: int) -> np.ndarray:
    """Wilder ATR whose true range never uses a close from another contract segment."""
    prev = b["close"].shift(1).where(b["seg"].eq(b["seg"].shift(1)))
    tr = pd.concat([b.high - b.low, (b.high - prev).abs(), (b.low - prev).abs()],
                   axis=1).max(axis=1)
    out = np.empty(len(b))
    for _s, idx in b.groupby("seg").indices.items():
        out[idx] = tr.iloc[idx].ewm(alpha=1 / period, adjust=False).mean().to_numpy()
    return out


def window(mod, key: str, after_attr="NO_NEW_ENTRY_AFTER"):
    if WINDOWS[key] is None:
        return mod
    a, b, sq = WINDOWS[key]
    mod.NO_NEW_ENTRY_BEFORE, mod.SQUARE_OFF = a, sq
    setattr(mod, after_attr, b)
    return mod


# ----------------------------------------------------------------------------- NIFTY 2-candle
def nifty(bars: pd.DataFrame, key: str) -> pd.DataFrame:
    fr = bars.copy()
    fr["sma"] = fr.groupby("seg")["close"].transform(lambda x: x.rolling(45).mean())
    sess = pd.Index(fr.index.date)
    typ = (fr.high + fr.low + fr.close) / 3
    vol = fr["volume"].clip(lower=0) + 1e-9
    fr["vwap"] = (typ * vol).groupby(sess).cumsum().values / vol.groupby(sess).cumsum().values
    fr["upper"] = fr[["vwap", "sma"]].max(axis=1)
    fr["lower"] = fr[["vwap", "sma"]].min(axis=1)
    fr["above"] = fr["low"] > fr["upper"]
    fr["below"] = fr["high"] < fr["lower"]
    fr["vix"] = np.nan
    fr = fr.dropna(subset=["sma"])
    engines._NF["fr"] = fr
    engines._NF["script"] = ra.scripts("nifty_2candle_vwap_sma45_")
    ov = {"VIX_MIN": None, "ADR_MIN": None}
    if WINDOWS[key]:
        a, b, sq = WINDOWS[key]
        ov.update(NO_NEW_ENTRY_BEFORE=a, NO_NEW_ENTRY_AFTER=b, SQUARE_OFF=sq)
    t = engines.nifty(cost=0.0, start=fr.index[0].date(), end=END, **ov)
    if t.empty:
        return t
    t = t[["entry_time", "dir", "gross", "risk", "lots"]].copy()
    t["risk"] = t["risk"] * t["lots"]
    return finish(t, bars)


# ----------------------------------------------------------------------------- SENSEX cluster
def fast_signals(hi, lo, cl, start, box_pct, min_candles):
    """Yield (i, direction, box_high, box_low) exactly as script scan(frame[:i+1], start)."""
    s = start
    for i in range(start, len(cl)):
        if i - s >= min_candles:
            bh, bl = hi[s:i].max(), lo[s:i].min()
            if cl[i] > bh:
                yield i, "long", bh, bl
            elif cl[i] < bl:
                yield i, "short", bh, bl
        lim = box_pct * cl[i]
        while s < i and hi[s : i + 1].max() - lo[s : i + 1].min() > lim:
            s += 1


def sensex(bars: pd.DataFrame, key: str) -> pd.DataFrame:
    live = window(silent(ra.load(ra.scripts("sensex_cluster_breakout_"), "sx_mcx")), key)
    atr = seg_atr(bars, live.ATR_PERIOD)
    cap = live.BOOK_BOX_ATR_MAX.get("boxatr")
    rows = []
    pos_i = 0
    for _d, fr in bars.groupby(bars.index.date):
        n = len(fr)
        hi, lo, cl, op = (fr[k].to_numpy(float) for k in ("high", "low", "close", "open"))
        a_day = atr[pos_i : pos_i + n]
        pos_i += n
        close_t = [(x + pd.Timedelta(minutes=5)).time() for x in fr.index]
        pos, count, start = None, 0, 0
        sigs = {}

        def rescan(st):
            sigs.clear()  # noqa: B023 - called only within this day's loop pass
            for i, dr, bh, bl in fast_signals(hi, lo, cl, st, live.BOX_PCT, live.MIN_CANDLES):  # noqa: B023
                sigs[i] = (dr, bh, bl)  # noqa: B023

        rescan(0)

        def close_legs(names, price, k):
            nonlocal pos
            sgn = 1 if pos["direction"] == "long" else -1
            for nm in names:
                leg = pos["legs"].pop(nm)
                pos["pts"] += leg["lots"] * sgn * (price - pos["entry"])
            if not pos["legs"]:
                rows.append({"entry_time": pos["t"], "dir": pos["direction"], "gross": pos["pts"],
                             "risk": pos["risk"] * pos["lots0"], "lots": pos["lots0"]})
                pos = None

        for k in range(n):
            ct = close_t[k]
            if pos is not None:
                lng = pos["direction"] == "long"
                if ct > live.SQUARE_OFF:
                    close_legs(list(pos["legs"]), op[k], k)
                    start = k + 1
                    rescan(start)
                    continue
                hit = [nm for nm, lg in pos["legs"].items()
                       if ((lo[k] <= lg["stop"]) if lng else (hi[k] >= lg["stop"]))]
                for nm in hit:
                    s_ = pos["legs"][nm]["stop"]
                    close_legs([nm], min(op[k], s_) if lng else max(op[k], s_), k)
                if pos is None:
                    start = k + 1
                    rescan(start)
                    continue
                best = (hi[k] - pos["entry"]) if lng else (pos["entry"] - lo[k])
                pos["mfe"] = max(pos["mfe"], best)
                live.advance_legs("bt", pos)
                if ct == live.SQUARE_OFF:
                    close_legs(list(pos["legs"]), cl[k], k)
                    start = k + 1
                    rescan(start)
                continue
            if ct >= live.SQUARE_OFF or k not in sigs:
                continue
            side, bh, bl = sigs[k]
            if not (live.NO_NEW_ENTRY_BEFORE <= ct <= live.NO_NEW_ENTRY_AFTER):
                continue
            if count >= live.MAX_TRADES_PER_DAY:
                continue
            lng = side == "long"
            frame = fr.iloc[: k + 1]
            if live.MIN_CLOSE_LOCATION is not None and \
                    live.close_location(fr.iloc[k], lng) < live.MIN_CLOSE_LOCATION:
                continue
            a = float(a_day[k])
            if not math.isfinite(a) or a <= 0:
                continue
            if cap is not None and bh - bl > cap * a:
                continue
            if live.MIN_BAR_ATR is not None and hi[k] - lo[k] < live.MIN_BAR_ATR * a:
                continue
            if live.MIN_DAY_POSITION is not None:
                dp = live.day_position(frame, lng)
                if dp is None or dp < live.MIN_DAY_POSITION:
                    continue
            if live.MAX_PRIOR_MOVE_PCT is not None:
                mv = live.prior_move_pct(frame, lng)
                if mv is None or mv >= live.MAX_PRIOR_MOVE_PCT:
                    continue
            entry = cl[k]
            stop = live.initial_index_stop(entry, bl, bh, a, lng)
            risk = (entry - stop) if lng else (stop - entry)
            if risk <= 0:
                continue
            legs = live.initial_legs(stop, 1)
            pos = {"direction": side, "entry": entry, "stop": stop, "atr": a, "mfe": 0.0,
                   "legs": legs, "t": fr.index[k] + pd.Timedelta(minutes=5), "risk": risk,
                   "pts": 0.0, "lots0": sum(x["lots"] for x in legs.values())}
            live.sync_position(pos)
            count += 1
        if pos is not None:
            close_legs(list(pos["legs"]), cl[-1], n - 1)
    return finish(pd.DataFrame(rows), bars)


# ----------------------------------------------------------------------------- BANKNIFTY CPR
def cpr(bars: pd.DataFrame, key: str) -> pd.DataFrame:
    m = silent(ra.load(ra.scripts("banknifty_cpr_price_action_"), "cpr_mcx"))
    tiers = m.TIERS
    if WINDOWS[key]:
        window(m, key)
        m.NO_ENTRY_WINDOWS = ()
        tiers = tuple(dataclasses.replace(t, last_entry=dtime(22, 25) if t.last_entry else None)
                      for t in tiers)
    g0 = bars.groupby(bars.index.date)
    groups = dict(list(g0))
    keys = sorted(groups)
    med = np.median([len(groups[k]) for k in keys])
    rows = []
    for prev, day in zip(keys[:-1], keys[1:], strict=True):
        p, g = groups[prev], groups[day]
        if len(p) < med * 0.5 or len(g) < med * 0.5 or p["seg"].iloc[0] != g["seg"].iloc[0]:
            continue
        # yesterday's levels re-expressed on today's scale
        if VOL_MATCH:  # yesterday's real levels in today's compressed space
            fac, kk = g["fac"].iloc[0], g["k"].iloc[0]
            lv = m.cpr_levels(to_space(p.raw_high.max(), fac, kk),
                              to_space(p.raw_low.min(), fac, kk),
                              to_space(p.raw_close.iloc[-1], fac, kk))
        else:  # yesterday's levels re-expressed on today's scale
            f = g["fac"].iloc[0] / p["fac"].iloc[0]
            lv = m.cpr_levels(p.high.max() * f, p.low.min() * f, p.close.iloc[-1] * f)
        mins = (g.index.hour * 60 + g.index.minute).to_numpy()
        o, h, l, c = (g[x].to_numpy(float) for x in ("open", "high", "low", "close"))  # noqa: E741
        r = m.replay(mins, o, h, l, c, lv, tiers=tiers)
        for t in r["trades"]:
            if "exit_i" not in t:
                t.update(exit_i=len(c) - 1, exit=c[-1])
            gr = (t["exit"] - t["entry"]) if t["long"] else (t["entry"] - t["exit"])
            rows.append({"entry_time": g.index[t["i"]], "dir": "long" if t["long"] else "short",
                         "gross": gr, "risk": t["risk"], "lots": 1})
    return finish(pd.DataFrame(rows), bars)


# ----------------------------------------------------------------------------- BNF 1m cluster
def bnf1m(b1: pd.DataFrame, key: str, vix: pd.Series | None = None,
          fill: str = "open") -> pd.DataFrame:
    """1m cluster replay. vix (optional, for index checks) gates VIX_MIN < v <= VIX_MAX at the
    signal bar's close. fill="open": a stop the bar opens through fills at the open (real);
    fill="level": at the stop level, as the research harness / script replay book it."""
    S = silent(ra.load(ra.scripts("banknifty_cluster_1m_"), "bnf1m_mcx"))
    window(S, key)
    atr_all = seg_atr(b1, S.ATR_PERIOD)
    ef = S.NO_NEW_ENTRY_BEFORE.hour * 60 + S.NO_NEW_ENTRY_BEFORE.minute
    et = S.NO_NEW_ENTRY_AFTER.hour * 60 + S.NO_NEW_ENTRY_AFTER.minute
    sq = S.SQUARE_OFF.hour * 60 + S.SQUARE_OFF.minute
    vix_all = None if vix is None else         vix.reindex(b1.index + pd.Timedelta(minutes=1), method="ffill").to_numpy(float)
    rows, base = [], 0
    for _d, g in b1.groupby(b1.index.date):
        n = len(g)
        atr = atr_all[base : base + n]
        vx = None if vix_all is None else vix_all[base : base + n]
        base += n
        if n < 200:
            continue
        hi, lo, cl, op = (g[x].to_numpy(float) for x in ("high", "low", "close", "open"))
        mins = (g.index.hour * 60 + g.index.minute).to_numpy()
        runhi, runlo = np.maximum.accumulate(hi), np.minimum.accumulate(lo)
        pos, taken, start = None, 0, 0
        sigs = {i: (dr, bh, bl) for i, dr, bh, bl in
                fast_signals(hi, lo, cl, 0, S.BOX_PCT, S.MIN_CANDLES)}
        i = 0
        while i < n:
            if mins[i] + 1 >= sq:  # bar closes at/after square-off
                if pos:
                    d = pos["d"]
                    st = pos["stop"]
                    if (lo[i] <= st) if d > 0 else (hi[i] >= st):
                        px = st if fill == "level" else (min(op[i], st) if d > 0 else max(op[i], st))
                    else:
                        px = cl[i]
                    rows.append(_r1(pos, (px - pos["entry"]) * d))
                    pos = None
                break
            if pos:
                d = pos["d"]
                pos["n"] += 1
                nb = pos["n"]
                if (lo[i] <= pos["stop"]) if d > 0 else (hi[i] >= pos["stop"]):
                    st = pos["stop"]  # a bar opening through the stop fills at its open
                    px = st if fill == "level" else (min(op[i], st) if d > 0 else max(op[i], st))
                    rows.append(_r1(pos, (px - pos["entry"]) * d))
                    pos, start = None, i + 1
                else:
                    pos["best"] = max(pos["best"], hi[i]) if d > 0 else min(pos["best"], lo[i])
                    mfe = (pos["best"] - pos["entry"]) * d
                    if not pos["locked"] and mfe >= S.LOCK_AT_R * pos["r"]:
                        lvl = pos["entry"] + d * S.LOCK_TO_R * pos["r"]
                        pos["stop"] = max(pos["stop"], lvl) if d > 0 else min(pos["stop"], lvl)
                        pos["locked"] = True
                    if not pos["locked"] and nb >= S.TIGHTEN_BARS:
                        lvl = pos["entry"] - d * S.TIGHTEN_R * pos["r"]
                        pos["stop"] = max(pos["stop"], lvl) if d > 0 else min(pos["stop"], lvl)
                    if nb == S.TIME_STOP_BARS and mfe < S.TIME_STOP_R * pos["r"]:
                        rows.append(_r1(pos, (cl[i] - pos["entry"]) * d))
                        pos, start = None, i + 1
                if pos is None:
                    sigs = {j: (dr, bh, bl) for j, dr, bh, bl in
                            fast_signals(hi, lo, cl, start, S.BOX_PCT, S.MIN_CANDLES)}
                i += 1
                continue
            if i in sigs and i + 1 < n:
                dr, bh, bl = sigs[i]
                lng = dr == "long"
                a = atr[i]
                box = bh - bl
                rng = hi[i] - lo[i]
                span = runhi[i] - runlo[i]
                dpos = None if span <= 0 else ((cl[i] - runlo[i]) / span if lng
                                               else (runhi[i] - cl[i]) / span)
                moved = ((cl[i] - runlo[i]) / runlo[i] * 100) if lng else \
                    ((runhi[i] - cl[i]) / runhi[i] * 100)
                ok = (ef <= mins[i] + 1 <= et and taken < S.MAX_TRADES_PER_DAY
                      and math.isfinite(a) and a > 0 and rng >= S.MIN_BAR_ATR * a
                      and S.MIN_BOX_ATR * a <= box <= S.MAX_BOX_ATR * a
                      and dpos is not None and dpos >= S.MIN_DAY_POSITION
                      and (S.MAX_PRIOR_MOVE_PCT is None or moved < S.MAX_PRIOR_MOVE_PCT)
                      and (vx is None or S.VIX_MIN < vx[i] <= S.VIX_MAX))
                if ok:
                    entry = op[i + 1]
                    edge = bl if lng else bh
                    capr = S.MAX_INITIAL_RISK_ATR * a
                    s0 = max(edge, entry - capr) if lng else min(edge, entry + capr)
                    if (entry > s0) if lng else (entry < s0):
                        r = abs(entry - s0)
                        dd = 1 if lng else -1
                        pos = {"d": dd, "entry": entry, "r": r, "stop": entry - dd * S.STOP_R * r,
                               "best": entry, "locked": False, "n": 0, "t": g.index[i + 1]}
                        taken += 1
            i += 1
        if pos:
            rows.append(_r1(pos, (cl[-1] - pos["entry"]) * pos["d"]))
    return finish(pd.DataFrame(rows), b1)


def _r1(pos, gross):
    return {"entry_time": pos["t"], "dir": "long" if pos["d"] > 0 else "short",
            "gross": gross, "risk": pos["r"], "lots": 1}


# ----------------------------------------------------------------------------- stats
def pf(x):
    loss = -x[x <= 0].sum()
    return round(x[x > 0].sum() / loss, 2) if loss > 0 else float("inf")


def stats(t: pd.DataFrame) -> dict:
    if t is None or t.empty:
        return {"trades": 0}
    t = t.sort_values("entry_time")
    ts = pd.to_datetime(t["entry_time"])
    pct = t["net"] / REF * 100
    yrs = pct.groupby(ts.dt.year).sum()
    curve = pct.cumsum()
    last2 = ts >= ts.max() - pd.Timedelta(days=730)
    last1 = ts >= ts.max() - pd.Timedelta(days=365)
    weeks = max((ts.max() - ts.min()).days / 7, 1)
    return {
        "trades": len(t), "per_wk": round(len(t) / weeks, 2),
        "win%": round(100 * (t.net > 0).mean(), 1), "PF": pf(t.net),
        "net%": round(pct.sum(), 1), "avgR": round(t.R.mean(), 3),
        "maxDD%": round(float((curve - curve.cummax()).min()), 1),
        "yrs+": f"{(yrs > 0).sum()}/{len(yrs)}",
        "PF_2y": pf(t.net[last2]), "win_2y": round(100 * (t.net[last2] > 0).mean(), 1),
        "net_2y%": round(pct[last2].sum(), 1), "PF_1y": pf(t.net[last1]),
    }


def main() -> int:
    global VOL_MATCH
    OUT.mkdir(exist_ok=True)
    res = []
    args = sys.argv[1:]
    if "--vol" in args:
        VOL_MATCH = True
        args.remove("--vol")
    tag = "vol_" if VOL_MATCH else ""
    which = args or ["nifty", "sensex", "cpr", "bnf1m"]
    for metal in ("GOLD", "SILVER"):
        b5 = load(metal, "5m")
        b1 = load(metal, "1m") if "bnf1m" in which and (DATA / f"{metal}_1m.parquet").is_file() else None
        for strat in which:
            for key in WINDOWS:
                if strat == "bnf1m":
                    if b1 is None:
                        continue
                    t = bnf1m(b1, key)
                else:
                    t = {"nifty": nifty, "sensex": sensex, "cpr": cpr}[strat](b5, key)
                t.to_csv(OUT / f"{tag}{metal}_{strat}_{key}.csv", index=False)
                row = {"metal": metal, "strategy": strat, "session": key, **stats(t)}
                if not t.empty:
                    row["grossPF"] = pf(t["gross"])
                res.append(row)
                print(row, flush=True)
    df = pd.DataFrame(res)
    df.to_csv(OUT / f"summary_{tag}{'_'.join(which)}.csv", index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

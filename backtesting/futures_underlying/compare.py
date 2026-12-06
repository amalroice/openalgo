"""Signals on index FUTURES instead of the spot index, for the live strategies (2026-12-06).

For each strategy the live rules are replayed twice over the last two years:
  SPOT signal   the current setup (spot 5m; NIFTY VWAP from summed NIFTY 50 stock volume)
  FUT  signal   the same rules on continuous front-month futures 5m bars (real volume VWAP,
                roll gaps back-adjusted so SMA / ATR / CPR levels do not jump at expiry)
and each trade is valued three ways:
  pts       the strategy's own points (spot points for SPOT, futures points for FUT) after
            the backtest's usual point cost, x lot
  future    (FUT signal) trade the future: real futures points x lot, brokerage Rs 40,
            STT 0.02% sell (0.05% from 2026-04-01), ~0.006% other charges, slippage a side
  option    trade the ITM option the live script buys, priced with Black-Scholes at India
            VIX (no option history exists here, so this is a model, identical for SPOT and
            FUT signals). FUT trades are priced at the spot level implied by the bar's basis.
            Costs Rs 40, STT 0.1% sell premium (0.15% from 2026-04-01), 0.035% exchange,
            0.5% premium slippage a side.

Strategies: NIFTY 2-candle (engines.nifty on the live script), BANKNIFTY CPR (engines.bnf on
the live script, VIX 12-25 band at entry), SENSEX cluster (live_vs_bt replay + the 0.6%
already-moved rule), NIFTY trend-day (paper). SENSEX futures barely trade (median 11
contracts a 5m bar), so its FUT rows are indicative only.

Run: uv run python backtesting/futures_underlying/compare.py
Data: data/<NAME>_FUT_5m.parquet from fetch_futures.py
"""

from __future__ import annotations

import math
import sys
import warnings
from datetime import time as dtime
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backtesting/robustness"))
sys.path.insert(0, str(ROOT / "backtesting/yearly_nov"))
sys.path.insert(0, str(ROOT / "backtesting/index_intraday"))
import engines as E  # noqa: E402
import run_all as ra  # noqa: E402
import trend_day as TD  # noqa: E402

IST = ra.IST
FIRST = pd.Timestamp("2024-12-06").date()
SPOT_FILE = {"NIFTY": "NIFTY_NSE_INDEX", "BANKNIFTY": "BANKNIFTY_NSE_INDEX", "SENSEX": "SENSEX_BSE_INDEX"}
LOT = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "SENSEX": 100}
FUT_SLIP = {"NIFTY": 0.5, "BANKNIFTY": 1.5, "SENSEX": 5.0}   # index points a side
IV_SCALE = {"NIFTY": 1.0, "BANKNIFTY": 1.15, "SENSEX": 1.0}
R = 0.065
STT_HIKE = pd.Timestamp("2026-04-01")
WEEKLY_NIFTY_FROM = pd.Timestamp("2019-02-11")    # NIFTY weekly options start; monthly before


# ============================================================================= data
def spot_bars(name: str) -> pd.DataFrame:
    b = ra.read5(SPOT_FILE[name])[["open", "high", "low", "close"]]
    b.index = b.index.tz_convert(IST)
    return b[(b.index.dayofweek < 5) & (b.index.time >= dtime(9, 15)) & (b.index.time <= dtime(15, 25))]


def monthly_expiries(name: str, days: pd.DatetimeIndex) -> set:
    """Last trading day on or before the month's last expiry weekday (the monthly expiry)."""
    out = set()
    tdays = pd.DatetimeIndex(sorted(set(days.normalize())))
    for (y, m), _ in pd.Series(0, index=tdays).groupby([tdays.year, tdays.month]):
        if name == "SENSEX":
            wd = 4 if pd.Timestamp(y, m, 1) < pd.Timestamp("2025-01-01") else (
                1 if pd.Timestamp(y, m, 1) < pd.Timestamp("2025-09-01") else 3)
        else:
            wd = 3 if pd.Timestamp(y, m, 1) < pd.Timestamp("2025-09-01") else 1
        last = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
        while last.weekday() != wd:
            last -= timedelta(days=1)
        cand = tdays[tdays <= last]
        if len(cand) and cand[-1].month == m:
            out.add(cand[-1].date())
    return out


def fut_bars(name: str, spot: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Front-month futures 5m bars, earlier contracts back-adjusted by each roll's basis jump."""
    f = pd.read_parquet(HERE / "data" / f"{name}_FUT_5m{suffix}.parquet")
    f.index = pd.to_datetime(f.index).tz_convert(IST)
    f = f[(f.index.dayofweek < 5) & (f.index.time >= dtime(9, 15)) & (f.index.time <= dtime(15, 25))]
    f = f[["open", "high", "low", "close", "volume"]].copy()
    basis = (f["close"] - spot["close"].reindex(f.index)).dropna()
    days = sorted(set(f.index.date))
    exp = monthly_expiries(name, pd.DatetimeIndex(pd.to_datetime(days)))
    adj = pd.Series(0.0, index=f.index)
    rolls = []
    for prev, day in zip(days[:-1], days[1:], strict=True):
        if prev not in exp:
            continue
        b_old = basis[basis.index.date == prev].iloc[-6:].median()
        b_new = basis[basis.index.date == day].iloc[1:7].median()
        gap = b_new - b_old
        if math.isfinite(gap):
            adj[adj.index.date < day] += gap
            rolls.append((day, round(gap, 1)))
    for k in ("open", "high", "low", "close"):
        f[k] = f[k] + adj
    f.attrs["rolls"] = rolls
    return f


def vix_series() -> pd.Series:
    v = ra.read5("INDIAVIX_NSE_INDEX")["close"]
    v.index = v.index.tz_convert(IST)
    return v


# ============================================================================= strategies
def nifty_frame(f: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """The 2-candle frame (load_frame) built on futures bars with their own volume."""
    m = E._nf_module({})
    day = pd.Index(f.index.date)
    span = f["high"] - f["low"]
    med = pd.Series(span.values, index=day).groupby(level=0).median()
    fr = f[span.values <= 10.0 * med.reindex(day).values].copy()
    fr["sma"] = fr["close"].rolling(m.SMA_PERIOD).mean()
    sess = pd.Index(fr.index.date)
    tp = (fr["high"] + fr["low"] + fr["close"]) / 3.0
    fr["vwap"] = (tp * fr["volume"]).groupby(sess).cumsum().values / fr["volume"].groupby(sess).cumsum().values
    fr["upper"] = fr[["vwap", "sma"]].max(axis=1)
    fr["lower"] = fr[["vwap", "sma"]].min(axis=1)
    fr["above"] = fr["low"] > fr["upper"] + m.MIN_CLEARANCE
    fr["below"] = fr["high"] < fr["lower"] - m.MIN_CLEARANCE
    fr["vix"] = vix.reindex(fr.index).ffill(limit=12)
    return fr.dropna(subset=["vwap", "sma"])


def run_nifty(bars: pd.DataFrame | None, vix: pd.Series) -> pd.DataFrame:
    E._nf_base()
    keep = E._NF["fr"]
    if bars is not None:
        E._NF["fr"] = nifty_frame(bars, vix)
    try:
        t = E.nifty(start=FIRST)
    finally:
        E._NF["fr"] = keep
    sgn = np.where(t["dir"] == "long", 1, -1)
    t["exit"] = t["entry"] + sgn * t["gross"] / t["lots"]
    t["t_in"] = t["entry_time"] + pd.Timedelta(minutes=5)
    t["t_out"] = t["exit_time"] + pd.Timedelta(minutes=5)
    t["pts"] = t["net"]
    return t


def bnf_pre(b: pd.DataFrame, vix: pd.Series) -> list:
    g0 = b.groupby(b.index.date)
    d = pd.DataFrame({"high": g0.high.max(), "low": g0.low.min(), "close": g0.close.last(), "n": g0.size()})
    d = d[d.n >= 40]
    groups = dict(list(g0))
    vx = vix.reindex(b.index).ffill(limit=12)
    days = list(d.index)
    pre = []
    for prev, day in zip(days[:-1], days[1:], strict=True):
        g = groups[day]
        pre.append((day, d.loc[prev, ["high", "low", "close"]].to_numpy(float),
                    (g.index.hour * 60 + g.index.minute).to_numpy(), g.open.to_numpy(float),
                    g.high.to_numpy(float), g.low.to_numpy(float), g.close.to_numpy(float), g.index,
                    vx.reindex(g.index).to_numpy(float)))
    return pre


def run_bnf(bars: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    E._bnf_base()
    keep = E._BNF["pre"]
    E._BNF["pre"] = bnf_pre(bars[["open", "high", "low", "close"]], vix)
    try:
        m = E.bnf_module()
        t = E.bnf(start=FIRST)
    finally:
        E._BNF["pre"] = keep
    t = t[(t.vix >= m.VIX_MIN) & (t.vix <= m.VIX_MAX)].copy()
    sgn = np.where(t["dir"] == "long", 1, -1)
    t["exit"] = t["entry"] + sgn * t["gross"]
    t["t_in"] = t["entry_time"] + pd.Timedelta(minutes=5)
    t["t_out"] = t["exit_time"] + pd.Timedelta(minutes=5)
    t["pts"] = t["net"]
    return t.reset_index(drop=True)


def run_sensex(bars: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """live_vs_bt.sensex_bt with the live 0.6% already-moved rule, on the given bars."""
    live = ra.load(ra.scripts("sensex_cluster_breakout_"), "sx_live_fut")
    live.log = lambda *_a, **_k: None
    bars = bars[["open", "high", "low", "close"]]
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(), (bars["low"] - prev).abs()],
                   axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / live.ATR_PERIOD, adjust=False).mean()
    vx = vix.reindex(bars.index).ffill(limit=12)
    br = ra.breadth_frame(bars.index, live.BREADTH_CONSTITUENTS)
    cap = live.BOOK_BOX_ATR_MAX.get("boxatr")
    rows = []
    for d, fr in bars.groupby(bars.index.date):
        if d < FIRST:
            continue
        hi, lo, cl, op = (fr[k].to_numpy(float) for k in ("high", "low", "close", "open"))
        pos, count, start = None, 0, 0

        def close_legs(names, price, why, k, fr=fr, d=d):
            nonlocal pos
            sgn = 1 if pos["direction"] == "long" else -1
            for n in names:
                leg = pos["legs"].pop(n)
                pos["pts"] += leg["lots"] * (sgn * (price - pos["entry"]) - live.COST_PTS)
                pos["gross"] += leg["lots"] * sgn * (price - pos["entry"])
            if not pos["legs"]:
                rows.append({"date": d, "dir": pos["direction"], "entry": pos["entry"], "exit": price,
                             "t_in": pos["t"], "t_out": fr.index[k] + pd.Timedelta(minutes=5),
                             "risk": pos["risk"], "lots": pos["lots0"], "pts": pos["pts"], "gross": pos["gross"],
                             "vix": pos["vix"]})
                pos = None

        for k in range(len(fr)):
            close_t = (fr.index[k] + pd.Timedelta(minutes=5)).time()
            if pos is not None:
                lng = pos["direction"] == "long"
                if close_t > live.SQUARE_OFF:
                    close_legs(list(pos["legs"]), op[k], "square-off", k)
                    start = k + 1
                    continue
                hit = [n for n, lg in pos["legs"].items()
                       if ((lo[k] <= lg["stop"]) if lng else (hi[k] >= lg["stop"]))]
                for n in hit:
                    s = pos["legs"][n]["stop"]
                    close_legs([n], min(op[k], s) if lng else max(op[k], s), "stop", k)
                if pos is None:
                    start = k + 1
                    continue
                best = (hi[k] - pos["entry"]) if lng else (pos["entry"] - lo[k])
                pos["mfe"] = max(pos["mfe"], best)
                live.advance_legs("bt", pos)
                if close_t == live.SQUARE_OFF:
                    close_legs(list(pos["legs"]), cl[k], "square-off", k)
                    start = k + 1
                continue
            if close_t >= live.SQUARE_OFF:
                continue
            frame = fr.iloc[: k + 1]
            sig, _ = live.scan(frame, start)
            if not sig:
                continue
            side = sig["direction"]
            if not (live.NO_NEW_ENTRY_BEFORE <= close_t <= live.NO_NEW_ENTRY_AFTER):
                continue
            if count >= live.MAX_TRADES_PER_DAY:
                continue
            if live.MIN_CLOSE_LOCATION is not None and \
                    live.close_location(fr.iloc[k], side == "long") < live.MIN_CLOSE_LOCATION:
                continue
            stamp = fr.index[k]
            v = vx.get(stamp, np.nan)
            b = br.loc[stamp]
            breadth = (int(b.adv), int(b.dec)) if b.readable >= live.BREADTH_MIN_STOCKS else None
            ok, _ = live.active_day(None if pd.isna(v) else float(v), breadth, live.BOOK_VIX_MIN["boxatr"])
            if not ok:
                continue
            a = float(atr.at[stamp])
            if not math.isfinite(a) or a <= 0:
                continue
            if cap is not None and sig["high"] - sig["low"] > cap * a:
                continue
            if live.MIN_BAR_ATR is not None and hi[k] - lo[k] < live.MIN_BAR_ATR * a:
                continue
            if live.MIN_DAY_POSITION is not None:
                dp = live.day_position(frame, side == "long")
                if dp is None or dp < live.MIN_DAY_POSITION:
                    continue
            if live.MAX_PRIOR_MOVE_PCT is not None:
                mv = live.prior_move_pct(frame, side == "long")
                if mv is None or mv >= live.MAX_PRIOR_MOVE_PCT:
                    continue
            lng = side == "long"
            entry = cl[k]
            stop = live.initial_index_stop(entry, sig["low"], sig["high"], a, lng)
            risk = (entry - stop) if lng else (stop - entry)
            if risk <= 0:
                continue
            legs = live.initial_legs(stop, 1)
            pos = {"direction": side, "entry": entry, "stop": stop, "atr": a, "mfe": 0.0, "legs": legs,
                   "t": stamp + pd.Timedelta(minutes=5), "risk": risk, "pts": 0.0, "gross": 0.0, "vix": v,
                   "lots0": sum(x["lots"] for x in legs.values())}
            live.sync_position(pos)
            count += 1
        if pos is not None:
            close_legs(list(pos["legs"]), cl[-1], "end", len(fr) - 1)
    t = pd.DataFrame(rows)
    t["exit"] = t["entry"] + np.where(t["dir"] == "long", 1, -1) * t["gross"] / t["lots"]
    return t


def td_dict(bars: pd.DataFrame, name: str) -> dict:
    """index_ideas.load() layout built from any 5m bars (09:15..15:10 candles)."""
    mod = bars.index.hour * 60 + bars.index.minute
    b = bars[(mod >= 555) & (mod < 915)]
    mod = np.asarray(b.index.hour * 60 + b.index.minute)
    uniq, day = np.unique(np.array(b.index.date), return_inverse=True)
    ds = np.searchsorted(day, np.arange(len(uniq)))
    de = np.r_[ds[1:], len(day)]
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    dh, dl = np.maximum.reduceat(h, ds), np.minimum.reduceat(lo, ds)
    return {"name": name, "o": o, "h": h, "lo": lo, "c": c, "mod": mod, "ds": ds, "de": de, "dates": uniq,
            "idx": b.index, "atr": pd.Series(dh - dl).rolling(14).mean().shift(1).to_numpy()}


def run_trend(bars: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    D = td_dict(bars, "NIFTY")
    e, side = TD.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], 0.7, 645, 840)
    rows = []
    o, h, lo, c = D["o"], D["h"], D["lo"], D["c"]
    for d in np.flatnonzero(e >= 0):
        if D["dates"][d] < FIRST:
            continue
        ei, s = int(e[d]), float(side[d])
        if ei >= D["de"][d]:
            continue
        entry = o[ei]
        sp = entry - s * 0.4 * D["atr"][d]
        xi, px = int(D["de"][d] - 1), None
        for i in range(ei, xi + 1):
            if (s > 0 and lo[i] <= sp) or (s < 0 and h[i] >= sp):
                px = (min(o[i], sp) if s > 0 else max(o[i], sp)) if i > ei else sp
                xi = i
                break
        if px is None:
            px = c[xi]
        rows.append({"date": D["dates"][d], "dir": "long" if s > 0 else "short", "entry": entry, "exit": px,
                     "t_in": D["idx"][ei], "t_out": D["idx"][xi] + pd.Timedelta(minutes=5),
                     "pts": s * (px - entry) - 3.0, "vix": vix.asof(D["idx"][ei])})
    return pd.DataFrame(rows)


# ============================================================================= valuation
def ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(spot: float, k: float, t: float, vol: float, call: bool) -> float:
    if t <= 0 or vol <= 0:
        return max(spot - k, 0.0) if call else max(k - spot, 0.0)
    d1 = (math.log(spot / k) + (R + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return spot * ncdf(d1) - k * math.exp(-R * t) * ncdf(d2)
    return k * math.exp(-R * t) * ncdf(-d2) - spot * ncdf(-d1)


def expiry_after(name: str, day: pd.Timestamp, monthly: set) -> pd.Timestamp:
    """Nearest option expiry after the trade day: weekly NIFTY / SENSEX, monthly BANKNIFTY."""
    if name == "BANKNIFTY" or (name == "NIFTY" and day < WEEKLY_NIFTY_FROM):
        for e in sorted(monthly):
            if pd.Timestamp(e) > day:
                return pd.Timestamp(e) + timedelta(hours=15, minutes=30)
        last = pd.Timestamp(max(monthly)) + timedelta(days=28)
        return last + timedelta(hours=15, minutes=30)
    if name == "SENSEX":
        wd = 4 if day < pd.Timestamp("2025-01-01") else (1 if day < pd.Timestamp("2025-09-01") else 3)
    else:
        wd = 3 if day < pd.Timestamp("2025-09-01") else 1
    d = day + timedelta(days=1)
    while d.weekday() != wd:
        d += timedelta(days=1)
    return d + timedelta(hours=15, minutes=30)


def value(t: pd.DataFrame, name: str, itm: int, basis: pd.Series | None, monthly: set) -> pd.DataFrame:
    """Add Rs columns: pts_rs, fut_rs (when basis given = futures trades), opt_rs."""
    lot = LOT[name]
    t = t.copy()
    t["pts_rs"] = t["pts"] * lot
    sgn = np.where(t["dir"] == "long", 1.0, -1.0)
    if basis is not None:
        stt = np.where(pd.to_datetime(t["date"]) >= STT_HIKE, 0.0005, 0.0002)
        notional = t["entry"] * lot
        t["fut_rs"] = (sgn * (t["exit"] - t["entry"]) - 2 * FUT_SLIP[name]) * lot - 40 - stt * t["exit"] * lot \
            - 0.00006 * 2 * notional
    opt = []
    bt = None if basis is None else basis.tz_localize(None)
    for r in t.itertuples():
        tin, tout = pd.Timestamp(r.t_in).tz_localize(None), pd.Timestamp(r.t_out).tz_localize(None)
        s_in, s_out = r.entry, r.exit
        if bt is not None:
            s_in -= bt.asof(tin - pd.Timedelta(minutes=5))
            s_out -= bt.asof(tout - pd.Timedelta(minutes=5))
        call = r.dir == "long"
        atm = round(s_in / STRIKE_STEP[name]) * STRIKE_STEP[name]
        k = atm - itm if call else atm + itm
        exp = expiry_after(name, pd.Timestamp(r.date), monthly)
        vol = (r.vix if r.vix == r.vix else 14.0) / 100 * IV_SCALE[name]
        y = 365 * 86400
        p_in = bs(s_in, k, (exp - tin).total_seconds() / y, vol, call)
        p_out = bs(s_out, k, (exp - tout).total_seconds() / y, vol, call)
        b, s = p_in * 1.005, p_out * 0.995
        stt = 0.0015 if pd.Timestamp(r.date) >= STT_HIKE else 0.001
        opt.append((s - b) * lot - 40 - stt * s * lot - 0.00035 * (b + s) * lot)
    t["opt_rs"] = opt
    return t


def st(x: pd.Series) -> str:
    x = x.dropna()
    if not len(x):
        return "   0"
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    eq = np.r_[0, x.cumsum()]
    pf = w / lo if lo else float("inf")
    return (f"{len(x):>3} w{(x > 0).mean() * 100:5.1f} PF {pf:4.2f} Rs{x.sum() / 1000:7.1f}k "
            f"DD {(np.maximum.accumulate(eq) - eq).max() / 1000:5.1f}k")


def main() -> None:
    vix = vix_series()
    plan = (("NIFTY 2-candle", "NIFTY", run_nifty, 100), ("BANKNIFTY CPR", "BANKNIFTY", run_bnf, 200),
            ("SENSEX cluster", "SENSEX", run_sensex, 100), ("NIFTY trend-day", "NIFTY", run_trend, 100))
    cache = {}
    allrows = []
    for label, name, fn, itm in plan:
        if name not in cache:
            sp = spot_bars(name)
            fu = fut_bars(name, sp)
            basis = (fu["close"] - sp["close"].reindex(fu.index)).dropna()
            last = min(sp.index[-1], fu.index[-1]).date()
            cache[name] = (sp, fu, basis, last, monthly_expiries(name, pd.DatetimeIndex(pd.to_datetime(
                sorted(set(fu.index.date))))))
            sys.stdout.write(f"{name}: {len(fu.attrs['rolls'])} rolls adjusted, e.g. {fu.attrs['rolls'][:3]}\n")
        sp, fu, basis, last, monthly = cache[name]
        sp = sp[sp.index.date <= last]
        fu = fu[fu.index.date <= last]
        a = fn(None if fn is run_nifty else sp, vix) if fn is run_nifty else fn(sp, vix)
        b = fn(fu, vix)
        a = value(a[pd.to_datetime(a["date"]).dt.date <= last], name, itm, None, monthly)
        b = value(b[pd.to_datetime(b["date"]).dt.date <= last], name, itm, basis, monthly)
        a["strategy"], b["strategy"] = label, label
        a["src"], b["src"] = "spot", "fut"
        allrows += [a, b]
        sys.stdout.write(f"\n=== {label}  ({FIRST} .. {last}; lot {LOT[name]}, option {itm}-pt ITM)\n")
        for per, lo_, hi_ in (("2 yrs", 2024, 2026), ("2025", 2025, 2025), ("2026", 2026, 2026)):
            ya = pd.to_datetime(a["date"]).dt.year
            yb = pd.to_datetime(b["date"]).dt.year
            aa, bb = a[(ya >= lo_) & (ya <= hi_)], b[(yb >= lo_) & (yb <= hi_)]
            sys.stdout.write(f"  {per}\n")
            sys.stdout.write(f"    spot signal, index pts      {st(aa.pts_rs)}\n")
            sys.stdout.write(f"    spot signal, OPTION (live)  {st(aa.opt_rs)}\n")
            sys.stdout.write(f"    fut signal,  fut pts        {st(bb.pts_rs)}\n")
            sys.stdout.write(f"    fut signal,  FUTURE traded  {st(bb.fut_rs)}\n")
            sys.stdout.write(f"    fut signal,  OPTION         {st(bb.opt_rs)}\n")
        same = set(zip(pd.to_datetime(a["date"]).dt.date, a["dir"], strict=True)) & \
            set(zip(pd.to_datetime(b["date"]).dt.date, b["dir"], strict=True))
        sys.stdout.write(f"  overlap: {len(same)} same day+direction of {len(a)} spot / {len(b)} fut trades\n")
    pd.concat(allrows, ignore_index=True).to_pickle(HERE / "out_trades.pkl")


if __name__ == "__main__":
    main()

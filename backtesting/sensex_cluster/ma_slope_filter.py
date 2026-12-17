"""SENSEX cluster: take a breakout only when a moving average's slope is not against it (user, 2026-12-17).

Gate, read on the 5m breakout candle: side x (MA now - MA `look` candles ago) >= -tol x ATR(14). tol 0 = the
MA must be flat or with the trade; tol > 0 also accepts a slightly opposing ("neutral") slope. MA = SMA of 7,
13, 21 or 45 five-minute closes running across days. With the live 2x NIFTY 50 breadth (ADR) filter and without.

Everything else is the live script through futures_underlying/compare.run_sensex, 1 lot, 10 pts cost. The gate
sits inside the replay, so a skipped breakout frees the day's trade slot as it would live.
Rs = index points x 20; opt = the 100-pt ITM weekly option priced with Black-Scholes at India VIX.

Run: uv run python backtesting/sensex_cluster/ma_slope_filter.py
"""

import itertools
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "futures_underlying"), str(ROOT / "robustness")]
import compare as C
import numpy as np
import pandas as pd

ra = C.ra
PERIODS, LOOKS, TOLS = (7, 13, 21, 45), (1, 3, 6), (0.0, 0.25, 0.5)
SPLIT, Y2 = pd.Timestamp("2023-01-01").date(), pd.Timestamp("2024-12-16").date()
C.FIRST = pd.Timestamp("2016-10-01").date()
LOT = 20
CACHE = Path(tempfile.gettempdir()) / "sensex_ma_slope_scans.pkl"    # delete after changing the live script
_load, _memo, _scan = ra.load, {}, {}
GATE = {"fn": None, "breadth": True}


def load(path, name):
    """The live module once, with cached scans and the slope gate hooked onto its already-moved check."""
    if name not in _memo:
        m = _memo[name] = _load(path, name)
        scan, moved, m.breadth_live = m.scan, m.prior_move_pct, m.BREADTH_MIN

        def cached(frame, start):
            k = (frame.index[-1], start)
            if k not in _scan:
                _scan[k] = scan(frame, start)
            return _scan[k]

        def gated(frame, lng):
            fn = GATE["fn"]
            return None if fn is not None and not fn(frame.index[-1], lng) else moved(frame, lng)

        m.scan, m.prior_move_pct = cached, gated
    _memo[name].BREADTH_MIN = _memo[name].breadth_live if GATE["breadth"] else None
    return _memo[name]


_br = {}
_bf = ra.breadth_frame


def breadth_frame(idx, names):
    if "x" not in _br:
        _br["x"] = _bf(idx, names)
    return _br["x"]


ra.load, ra.breadth_frame = load, breadth_frame


def stats(x):
    if not len(x):
        return {"n": 0, "win": 0, "pf": 0, "rs": 0, "avg": 0, "dd": 0}
    eq = np.r_[0, x.cumsum()]
    return {"n": len(x), "win": round(100 * (x > 0).mean(), 1), "pf": round(x[x > 0].sum() / max(-x[x < 0].sum(), 1e-9), 2),
            "rs": round(x.sum()), "avg": round(x.mean()), "dd": round((eq - np.maximum.accumulate(eq)).min())}


def line(t, col="rs"):
    out = []
    for lab, m in (("10y", t.date == t.date), ("16-22", t.date < SPLIT), ("23+", t.date >= SPLIT), ("2y", t.date >= Y2)):
        s = stats(t.loc[m, col])
        out.append(f"{lab} n{s['n']:5d} w{s['win']:5.1f} PF {s['pf']:4.2f} Rs{s['rs'] / 1000:7.1f}k DD{s['dd'] / 1000:6.1f}k")
    return " | ".join(out)


D = {}


def prepare():
    """Bars, VIX and every MA slope in ATRs, once per process."""
    if D:
        return
    if CACHE.exists():
        _scan.update(pickle.loads(CACHE.read_bytes()))  # noqa: S301 - written by this script
    bars, vix = C.spot_bars("SENSEX"), C.vix_series()
    c = bars["close"]
    pc = c.shift(1)
    tr = pd.concat([bars.high - bars.low, (bars.high - pc).abs(), (bars.low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    sl = {}
    for kind, p in itertools.product(("sma", "ema"), PERIODS):
        ma = c.rolling(p).mean() if kind == "sma" else c.ewm(span=p, adjust=False).mean()
        for k in LOOKS:
            sl[kind, p, k] = ((ma - ma.shift(k)) / atr).to_dict()
    D.update(bars=bars, vix=vix, sl=sl)


def job(task):
    """Replay one variant: (breadth on, MA kind, periods that must all agree, look, tol). No periods = no gate."""
    prepare()
    b, kind, periods, k, tol = task
    s = [D["sl"][kind, p, k] for p in periods]

    def fn(stamp, lng):
        return all((1 if lng else -1) * x[stamp] >= -tol for x in s)

    GATE.update(fn=fn if s else None, breadth=b)
    t = C.run_sensex(D["bars"], D["vix"])
    t["rs"] = t.pts * LOT
    return task, t


def main():
    prepare()
    bars, sl = D["bars"], D["sl"]
    print("bars", bars.index[0], bars.index[-1])
    t0 = time.time()
    base = {b: job((b, "sma", (), 1, 0.0))[1] for b in (True, False)}
    CACHE.write_bytes(pickle.dumps(_scan))
    print(f"base runs {time.time() - t0:.0f}s")
    tasks = [(b, "sma", (p,), k, tol) for b in (True, False) for p, k, tol in itertools.product(PERIODS, LOOKS, TOLS)]
    tasks += [(b, "sma", PERIODS, k, tol) for b in (True, False) for k, tol in itertools.product(LOOKS, (0.0, 0.25))]
    tasks += [(b, "ema", (p,), k, 0.0) for b in (True, False) for p, k in itertools.product(PERIODS, LOOKS)]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as ex:
        done = dict(ex.map(job, tasks))
    print(f"{len(tasks)} variants, {time.time() - t0:.0f}s")
    rows, res = [], {}
    for b in (True, False):
        tag = "ADR on " if b else "ADR off"
        print(f"\n=== {tag}\n{'no slope filter':24s} {line(base[b])}")
        for p, k, tol in itertools.product(PERIODS, LOOKS, TOLS):
            t = res[b, p, k, tol] = done[b, "sma", (p,), k, tol]
            rows.append({"adr": b, "ma": p, "look": k, "tol": tol,
                         **{f"{w}_{q}": v for w, m in (("tr", t.date < SPLIT), ("ck", t.date >= SPLIT), ("y2", t.date >= Y2), ("all", t.date == t.date))
                            for q, v in stats(t.rs[m]).items()}})
            print(f"SMA{p:<2d} over {k} tol {tol:<4g}     {line(t)}")
        for k, tol in itertools.product(LOOKS, (0.0, 0.25)):
            print(f"all four over {k} tol {tol:<4g} {line(done[b, "sma", PERIODS, k, tol])}")
        print("EMA check, tol 0")
        for p, k in itertools.product(PERIODS, LOOKS):
            print(f"EMA{p:<2d} over {k}              {line(done[b, 'ema', (p,), k, 0.0])}")

    print("\n=== Are the trades the slope is against really worse? Live trades split by slope (tol 0), Rs per trade")
    for b in (True, False):
        t = base[b]
        sig, sg = t.t_in - pd.Timedelta(minutes=5), np.where(t.dir == "long", 1, -1)
        for p, k in itertools.product(PERIODS, LOOKS):
            against = sg * np.array([sl["sma", p, k][x] for x in sig]) < 0
            x, y = t.rs[against], t.rs[~against]
            tt = (y.mean() - x.mean()) / (x.var() / max(len(x), 1) + y.var() / len(y)) ** 0.5 if len(x) > 2 else np.nan
            r = t.date >= SPLIT
            print(f"ADR {'on ' if b else 'off'} SMA{p:<2d} over {k}: against {len(x):4d} PF {stats(x)['pf']:4.2f} avg {stats(x)['avg']:5d} "
                  f"(23+ {stats(t.rs[against & r])['avg']:5d}) | not against {len(y):4d} PF {stats(y)['pf']:4.2f} avg {stats(y)['avg']:5d} "
                  f"(23+ {stats(t.rs[~against & r])['avg']:5d}) | t {tt:5.2f}")

    R = pd.DataFrame(rows)
    R.to_csv(Path(__file__).with_name("ma_slope_filter_results.csv"), index=False)
    print("\n=== Count of 36 variants ahead of the same book without the filter")
    for b in (True, False):
        z = R[R.adr == b]
        for w, m in (("tr", base[b].date < SPLIT), ("ck", base[b].date >= SPLIT), ("y2", base[b].date >= Y2)):
            s = stats(base[b].rs[m])
            print(f"ADR {'on ' if b else 'off'} {w}: PF better {int((z[f'{w}_pf'] > s['pf']).sum())}, Rs better {int((z[f'{w}_rs'] > s['rs']).sum())}")
    print("\n=== Best by 2016-22 PF in each book, as options (Black-Scholes), and by year")
    mon = C.monthly_expiries("SENSEX", pd.DatetimeIndex(pd.to_datetime(sorted(set(bars.index.date)))))
    yr = {}
    for b in (True, False):
        top = R[R.adr == b].sort_values("tr_pf", ascending=False).iloc[0]
        key = (b, int(top.ma), int(top.look), float(top.tol))
        for lab, t in (("no filter", base[b]), (f"SMA{key[1]} over {key[2]} tol {key[3]:g}", res[key])):
            v = C.value(t, "SENSEX", 100, None, mon)
            lab = f"ADR {'on' if b else 'off'} {lab}"
            print(f"{lab:34s} {line(v, 'opt_rs')}")
            yr[lab] = t.rs.groupby(pd.to_datetime(t.date).dt.year).sum().round()
    print(pd.DataFrame(yr).to_string())


if __name__ == "__main__":
    main()

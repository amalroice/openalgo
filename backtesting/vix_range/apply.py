"""Do VIX-implied range features help the NIFTY-linked strategies?

E_pts = entry x VIX/100/sqrt(252) at the last completed 5m bar before entry (the implied 1-sd day move).
Features at entry, from completed bars of the day only (no lookahead):
  used  = (day high - day low so far) / E_pts          how much of a normal day's range is spent
  room  = long: (low so far + 1 E - entry) / E          what is left of a 1-E range in the trade's way
          short: (entry - (high so far - 1 E)) / E
  moved = direction x (entry - 09:15 open) / E          how far the index already went the trade's way
Also tests a VIX-range profit target: low so far + k E (long) / high so far - k E (short).

Run: uv run python backtesting/vix_range/apply.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "futures_underlying"))
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402

SQ = np.sqrt(252)
OUT = HERE / "out"


def load():
    nf = pd.read_pickle(OUT / "t_nifty2c.pkl")
    bn = pd.read_pickle(OUT / "t_bnfcpr.pkl")
    sx = pd.read_pickle(OUT / "t_sensex.pkl")
    td = pd.read_pickle(OUT / "t_trend.pkl")
    sgn = lambda s: np.where(s.astype(str).isin(["long", "1", "1.0", "BUY"]) | (pd.to_numeric(s, errors="coerce") > 0), 1, -1)  # noqa: E731
    rows = [
        ("NIFTY 2-candle", "NIFTY", 65, 3.0, pd.DataFrame({"t_in": nf.entry_time, "t_out": nf.exit_time, "dir": sgn(nf.dir), "entry": nf.entry, "pnl": nf.net})),
        ("BANKNIFTY CPR", "BANKNIFTY", 30, 5.0, pd.DataFrame({"t_in": bn.entry_time, "t_out": bn.exit_time, "dir": sgn(bn.dir), "entry": bn.entry, "pnl": bn.net})),
        ("SENSEX cluster", "SENSEX", 20, 10.0, pd.DataFrame({"t_in": sx.t_in, "t_out": sx.t_out, "dir": sgn(sx.dir), "entry": sx.entry, "pnl": sx.pts})),
        ("NIFTY trend-day", "NIFTY", 65, 3.0, pd.DataFrame({"t_in": td.t_in, "t_out": td.t_out, "dir": sgn(td.dir), "entry": td.entry, "pnl": td.pts})),
    ]
    return rows


def features(t, bars, vix):
    t = t.copy()
    for c in ("t_in", "t_out"):
        s = pd.to_datetime(t[c])
        t[c] = s.dt.tz_localize("Asia/Kolkata") if s.dt.tz is None else s.dt.tz_convert("Asia/Kolkata")
    days = {d: g for d, g in bars.groupby(bars.index.date)}
    out = []
    for r in t.itertuples():
        g = days.get(r.t_in.date())
        v = vix.asof(r.t_in - pd.Timedelta(minutes=5))
        if g is None or not (5 < v < 100):
            out.append((np.nan,) * 4 + ((),))
            continue
        so = g[g.index < r.t_in]
        e = r.entry * v / 100 / SQ
        if len(so) == 0:
            out.append((e, np.nan, np.nan, np.nan, ()))
            continue
        hs, ls, o = so.high.max(), so.low.min(), so.open.iloc[0]
        used = (hs - ls) / e
        room = (ls + e - r.entry) / e if r.dir > 0 else (r.entry - (hs - e)) / e
        moved = r.dir * (r.entry - o) / e
        path = g[(g.index >= r.t_in) & (g.index < r.t_out)]
        fav = tuple(path.high.cummax().to_numpy()) if r.dir > 0 else tuple(path.low.cummin().to_numpy())
        out.append((e, used, room, moved, (hs, ls, fav[-1] if fav else np.nan)))
    t[["E", "used", "room", "moved", "ext"]] = pd.DataFrame(out, index=t.index)
    return t


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def line(x):
    return f"{len(x):4d} {pf(x):5.2f} {x.sum():8.0f}" if len(x) else f"{0:4d}   -          -"


def bucket_report(name, t, col, bins):
    t = t.dropna(subset=[col])
    b = pd.cut(t[col], bins)
    tr, te = t.date < pd.Timestamp("2024-01-01"), t.date >= pd.Timestamp("2024-01-01")
    print(f"  {col:5s} bucket        train: n   PF    pts    | test 2024+: n   PF    pts")
    for k in b.cat.categories:
        m = b == k
        print(f"  {str(k):18s} {line(t.pnl[m & tr])}   |   {line(t.pnl[m & te])}")


def main():
    vix = C.vix_series()
    vix = vix[(vix > 5) & (vix < 100)]
    bars = {n: C.spot_bars(n) for n in ("NIFTY", "BANKNIFTY", "SENSEX")}
    allt = {}
    for name, idx, lot, cost, t in load():
        t = features(t, bars[idx], vix)
        t["date"] = t.t_in.dt.tz_localize(None).dt.normalize()
        t = t[t.date >= pd.Timestamp("2016-10-01")]
        allt[name] = (t, lot, cost)
        tr, te = t[t.date < "2024-01-01"], t[t.date >= "2024-01-01"]
        print(f"\n=== {name} ({idx}) all trades: train {line(tr.pnl)} | test {line(te.pnl)}  (n PF pts)")
        bucket_report(name, t, "used", [-0.01, 0.4, 0.6, 0.8, 1.0, 1.3, 9])
        bucket_report(name, t, "room", [-9, 0, 0.2, 0.4, 0.6, 9])
        bucket_report(name, t, "moved", [-9, -0.3, 0, 0.3, 0.6, 1.0, 9])
    pd.to_pickle(allt, OUT / "features.pkl")


if __name__ == "__main__":
    main()

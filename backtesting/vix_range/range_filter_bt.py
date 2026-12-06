"""Backtest: skip an entry when its target lies outside the VIX-expected range.

Base = live rules with every other filter OFF (dump_nofilter.py / dump_1m_nofilter.py).
E (implied 1-sd day move, points) = entry x India VIX / 100 / sqrt(252), VIX of the last completed bar.
Target: BANKNIFTY CPR its own level target; the others have no fixed target, so 1R / 1.5R / 2R
from the initial stop distance (R) are tested as the "target".
Range band:
  dyn    long ceiling = day low so far + m x E,  short floor = day high so far - m x E
  static long ceiling = 09:15 open + m x E,      short floor = 09:15 open - m x E
Skip the trade if its target is beyond the band (post-hoc: a skipped signal does not free the slot
for a later one, so the filtered books slightly under-count trades).

Run: uv run python backtesting/vix_range/range_filter_bt.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "futures_underlying"))
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402

SQ = np.sqrt(252)
SPLIT = pd.Timestamp("2024-01-01")


def tz(s):
    s = pd.to_datetime(s)
    return s.dt.tz_localize("Asia/Kolkata") if s.dt.tz is None else s.dt.tz_convert("Asia/Kolkata")


def sgn(s):
    return np.where(s.astype(str) == "long", 1, -1)


def books():
    nf = pd.read_pickle(OUT / "nf_nifty2c.pkl")
    bn = pd.read_pickle(OUT / "nf_bnfcpr.pkl")
    sx = pd.read_pickle(OUT / "nf_sensex.pkl")
    td = pd.read_pickle(OUT / "nf_trend.pkl")
    D = C.td_dict(C.spot_bars("NIFTY"), "NIFTY")
    atr = pd.Series(D["atr"], index=pd.to_datetime(D["dates"]))
    td_risk = 0.4 * pd.to_datetime(td.date).map(atr).to_numpy(float)
    b = [
        ("NIFTY 2-candle", "NIFTY", 65, pd.DataFrame({"t_in": tz(nf.entry_time), "dir": sgn(nf.dir), "entry": nf.entry,
                                                     "risk": nf.risk, "target": np.nan, "pnl": nf.net})),
        ("BANKNIFTY CPR", "BANKNIFTY", 30, pd.DataFrame({"t_in": tz(bn.entry_time), "dir": sgn(bn.dir), "entry": bn.entry,
                                                        "risk": bn.risk, "target": bn.target, "pnl": bn.net})),
        ("SENSEX cluster", "SENSEX", 20, pd.DataFrame({"t_in": tz(sx.t_in), "dir": sgn(sx.dir), "entry": sx.entry,
                                                       "risk": sx.risk, "target": np.nan, "pnl": sx.pts})),
        ("NIFTY trend-day", "NIFTY", 65, pd.DataFrame({"t_in": tz(td.t_in), "dir": sgn(td.dir), "entry": td.entry,
                                                        "risk": td_risk, "target": np.nan, "pnl": td.pts})),
    ]
    p1 = OUT / "t_bnf1m_nofilter.pkl"
    if p1.exists():
        c1 = pd.read_pickle(p1).dropna(subset=["entry"])
        d = sgn(c1.dir)
        edge = np.where(d > 0, c1.box_lo, c1.box_hi)
        risk = np.minimum(np.abs(c1.entry - edge), c1.max_risk_atr * c1.atr)
        b.append(("BANKNIFTY 1m cluster", "BANKNIFTY1M", 30, pd.DataFrame({
            "t_in": tz(c1.entry_time), "dir": d, "entry": c1.entry, "risk": risk, "target": np.nan, "pnl": c1.net,
            "hs": c1.hs, "ls": c1.ls, "o": c1.open, "vix_in": c1.vix})))
    return b


def features(t, bars, vix):
    t = t.copy()
    if "hs" in t:  # 1m book carries its own day-so-far values
        t["E"] = t.entry * t.vix_in / 100 / SQ
        return t
    days = {d: g for d, g in bars.groupby(bars.index.date)}
    E, hs, ls, op = [], [], [], []
    for r in t.itertuples():
        g = days.get(r.t_in.date())
        if g is None:
            E.append(np.nan), hs.append(np.nan), ls.append(np.nan), op.append(np.nan)
            continue
        known = g[g.index < r.t_in]
        if r.t_in in g.index and abs(g.close.at[r.t_in] - r.entry) < 0.01:
            known = g[g.index <= r.t_in]
        if len(known) == 0:
            known = g.iloc[:1]
        v = vix.asof(known.index[-1])
        E.append(r.entry * v / 100 / SQ if 5 < v < 100 else np.nan)
        hs.append(known.high.max()), ls.append(known.low.min()), op.append(g.open.iloc[0])
    t["E"], t["hs"], t["ls"], t["o"] = E, hs, ls, op
    return t


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def stat(x, lot):
    return f"{len(x):5d} {pf(x):5.2f} {x.sum() * lot:9.0f}"


def main():
    vix = C.vix_series()
    vix = vix[(vix > 5) & (vix < 100)]
    bars = {n: C.spot_bars(n) for n in ("NIFTY", "BANKNIFTY", "SENSEX")}
    res = []
    for name, idx, lot, t in books():
        t = features(t, bars.get(idx), vix)
        t = t[(t.t_in.dt.tz_localize(None) >= pd.Timestamp("2016-10-01"))].dropna(subset=["E"])
        tr = t.t_in.dt.tz_localize(None) < SPLIT
        print(f"\n=== {name}  (filters off)   train 2016-10..2023: n PF Rs/lot | test 2024..2026-12: n PF Rs/lot")
        print(f"  base, no VIX-range filter          {stat(t.pnl[tr], lot)} | {stat(t.pnl[~tr], lot)}")
        tgts = [("own target", None)] if name == "BANKNIFTY CPR" else [(f"{r}R", r) for r in (1.0, 1.5, 2.0)]
        for tname, r in tgts:
            tgt = t.target if r is None else t.entry + t.dir * r * t.risk
            for band in ("dyn", "static"):
                for m in (1.0, 1.5, 2.0):
                    if band == "dyn":
                        ok = np.where(t.dir > 0, tgt <= t.ls + m * t.E, tgt >= t.hs - m * t.E)
                    else:
                        ok = np.where(t.dir > 0, tgt <= t.o + m * t.E, tgt >= t.o - m * t.E)
                    k = t[ok]
                    ktr = k.t_in.dt.tz_localize(None) < SPLIT
                    lbl = f"  {tname:10s} {band:6s} m={m:<4}"
                    print(f"{lbl:36s} {stat(k.pnl[ktr], lot)} | {stat(k.pnl[~ktr], lot)}   skipped {100 - ok.mean() * 100:4.1f}%")
                    res.append({"strategy": name, "target": tname, "band": band, "m": m,
                                "pf_tr": pf(k.pnl[ktr]), "pf_te": pf(k.pnl[~ktr]), "rs_tr": k.pnl[ktr].sum() * lot,
                                "rs_te": k.pnl[~ktr].sum() * lot, "base_pf_tr": pf(t.pnl[tr]), "base_pf_te": pf(t.pnl[~tr]),
                                "base_rs_tr": t.pnl[tr].sum() * lot, "base_rs_te": t.pnl[~tr].sum() * lot,
                                "skipped": 1 - ok.mean()})
    r = pd.DataFrame(res)
    r.to_pickle(OUT / "range_filter_results.pkl")
    better = r[(r.pf_tr > r.base_pf_tr) & (r.pf_te > r.base_pf_te) & (r.rs_tr >= r.base_rs_tr) & (r.rs_te >= r.base_rs_te)]
    print("\nvariants better than base on PF AND rupees in BOTH periods:")
    print(better[["strategy", "target", "band", "m", "pf_tr", "base_pf_tr", "pf_te", "base_pf_te", "rs_tr", "base_rs_tr",
                  "rs_te", "base_rs_te", "skipped"]].round(2).to_string() if len(better) else "  none")


if __name__ == "__main__":
    main()

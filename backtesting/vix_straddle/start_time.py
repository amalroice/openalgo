"""Start-time sweep of the modelled VIX straddle: 09:20 range and day filter, entry 09:20..11:00.

Run: uv run python backtesting/vix_straddle/start_time.py
"""

import sys
from datetime import date, time, timedelta

sys.path.insert(0, "C:/OpenAlgo/openalgo/backtesting/vix_straddle")
sys.argv = ["x", "2016-10-01", "2026-12-15", "trading"]
import numpy as np
import pandas as pd
import straddle_bt as S

pd.set_option("display.width", 220)
S.CLOCK = "trading"
b = S.C.spot_bars("NIFTY")
v = S.C.vix_series()
v = v[(v > 5) & (v < 100)]
v.index = v.index.tz_convert("Asia/Kolkata").tz_localize(None)
vi, vv = v.index.values, v.values


def V(t):
    i = np.searchsorted(vi, np.datetime64(t), "right") - 1
    return vv[i] if i >= 0 else np.nan


TR = set(b.index.date)
S.TRADING.update(TR)
days = [(d, g) for d, g in b.groupby(b.index.date)]


def run(start, sc=1.0, first=date(2016, 10, 1), keep=False):
    out = []
    prev = None
    for d, g in days:
        rng = float(g.high.max() - g.low.min())
        p, prev = prev, rng
        if d < first or p is None or len(g) < 60:
            continue
        ix = g.index.tz_localize(None)
        o = float(g.open.iloc[0])
        v0 = V(ix[0])
        e = o * v0 / 100 / 252**0.5
        if not e == e or p > 1.6 * e or g.high.iloc[0] - g.low.iloc[0] > 0.4 * e:
            continue
        hi, lo = o + e, o - e
        H, L, O, C = (g[k].to_numpy(float) for k in ("high", "low", "open", "close"))
        ct = [t + timedelta(minutes=5) for t in ix]
        k0 = next((i for i, t in enumerate(ct) if t.time() >= start), None)
        if k0 is None or ct[k0].time() != start:
            continue
        if k0 > 0 and (H[1 : k0 + 1].max() >= hi or L[1 : k0 + 1].min() <= lo):
            continue
        x = S.weekly_expiry(pd.Timestamp(d), TR)
        K = round(C[k0] / 50) * 50
        pr = lambda s, t: S.straddle(
            s, K, S.t_years(t, x), max(V(t - timedelta(minutes=5)), 5) / 100 * sc
        )
        pin = pr(C[k0], ct[k0])
        why = "time"
        for i in range(k0 + 1, len(g)):
            if H[i] >= hi or L[i] <= lo:
                s = max(O[i], hi) if H[i] >= hi else min(O[i], lo)
                t = ct[i] - timedelta(minutes=2.5)
                why = "range"
                break
            s, t = C[i], ct[i]
            if pr(s, t) >= 1.25 * pin:
                why = "premium"
                break
            if t.time() >= time(15, 15):
                break
        po = pr(s, t)
        a, q = pin - 2, po + 2
        stt = 0.0015 if d >= date(2026, 4, 1) else 0.001
        out.append(
            (
                pd.Timestamp(d),
                K,
                pin,
                po,
                why,
                str(t.time())[:5],
                (a - q) * 65 - 80 - stt * a * 65 - 0.00035 * (a + q) * 65,
                x.date() == d,
            )
        )
    return pd.DataFrame(out, columns="day K in_ out why t rs exp".split())


def st(x):
    r = x.rs
    eq = r.cumsum()
    dd = min((eq - eq.cummax().clip(lower=0)).min(), 0)
    return f"n {len(r):4d} win {100 * (r > 0).mean():4.1f} PF {r[r > 0].sum() / -r[r < 0].sum():4.2f} net {r.sum():9,.0f} avg {r.mean():6,.0f} DD {dd:8,.0f}"


T = {
    s: run(time(*s))
    for s in [(9, 20), (9, 30), (9, 45), (9, 55), (10, 0), (10, 5), (10, 15), (10, 30), (11, 0)]
}
print("YESTERDAY IV sensitivity")
for sc in (0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3):
    print(
        sc,
        [
            run(time(*s), sc, date(2026, 12, 15))[["K", "in_", "out", "why", "t", "rs"]]
            .round(0)
            .values.tolist()
            for s in ((9, 20), (10, 0))
        ],
    )
for lab, a in (
    ("10y", "2016-10-01"),
    ("5y", "2021-12-16"),
    ("2y", "2024-12-16"),
    ("1y", "2025-12-16"),
    ("Dec26", "2026-12-01"),
):
    print("\n", lab)
    [
        print("  %02d:%02d" % s, st(t[t.day >= a]))
        for s, t in T.items()
        if lab != "Dec26" or s in ((9, 20), (10, 0))
    ]
A, B = T[(9, 20)], T[(10, 0)]
print(
    "\nby year 09:20 vs 10:00\n",
    pd.DataFrame(
        {"0920": A.groupby(A.day.dt.year).rs.sum(), "1000": B.groupby(B.day.dt.year).rs.sum()}
    )
    .round()
    .to_string(),
)
for n, t in (("0920", A), ("1000", B)):
    print(n, "expiry", st(t[t.exp]), "| other", st(t[~t.exp]))
m = A.merge(B, on="day", how="outer").fillna({"rs_x": 0, "rs_y": 0})
dif = m.rs_y - m.rs_x
for a in ("2016-10-01", "2024-12-16"):
    q = dif[m.day >= a]
    print(
        "daily diff since",
        a,
        "mean",
        round(q.mean()),
        "t",
        round(q.mean() / q.std() * len(q) ** 0.5, 2),
    )
print("IV scale 2y/10y")
for sc in (0.9, 1.1):
    for s in ((9, 20), (10, 0)):
        t = run(time(*s), sc)
        print(sc, s, "10y", st(t), "| 2y", st(t[t.day >= "2024-12-16"]))
print(A[A.day >= "2026-12-01"].round(0).to_string())
print(B[B.day >= "2026-12-01"].round(0).to_string())

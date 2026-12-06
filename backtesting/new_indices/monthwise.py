"""Month-by-month results of the afternoon momentum rule on NIFTYNXT50 and MIDCPNIFTY, with an ATM option leg.

Rule: first 5m close 12:00-15:00 >= 0.5 x ATR14 from the 09:15 open -> trade with it, stop 0.3 ATR on
the index, no target, exit 15:15 (search.py fills, 0.02% cost on index points).
Option leg: the ATM CE (long) / PE (short), nearest MONTHLY expiry after the trade day (last Thursday
to 2025-08, last Tuesday after), Black-Scholes at India VIX x IV_SCALE (no option history here: a
model). Costs Rs 40, STT 0.1% sell premium (0.15% from 2026-04-01), 0.035% exchange, and a
bid-ask SLIP of the premium a side, shown at two levels because these chains are thin.

Run: uv run python backtesting/new_indices/monthwise.py [first month, default 2024-01]
"""

from __future__ import annotations

import math
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "backtesting/yearly_nov"))
import run_all as ra  # noqa: E402
import search as S  # noqa: E402

K, STOP, W0, W1 = 0.5, 0.3, 720, 900
SPEC = {"NIFTYNXT50": {"lot": 25, "step": 100}, "MIDCPNIFTY": {"lot": 120, "step": 25}}
IV_SCALE = 1.25                     # these indices' implied vol vs India VIX (assumption)
SLIPS = (0.01, 0.03)                # premium a side
R = 0.065


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(s, k, t, v, call):
    if t <= 0:
        return max(s - k, 0.0) if call else max(k - s, 0.0)
    d1 = (math.log(s / k) + (R + v * v / 2) * t) / (v * math.sqrt(t))
    d2 = d1 - v * math.sqrt(t)
    return s * ncdf(d1) - k * math.exp(-R * t) * ncdf(d2) if call else \
        k * math.exp(-R * t) * ncdf(-d2) - s * ncdf(-d1)


def monthly_expiry_after(day: pd.Timestamp) -> pd.Timestamp:
    d = day
    for _ in range(3):
        wd = 3 if d < pd.Timestamp("2025-09-01") else 1
        last = d + pd.offsets.MonthEnd(0)
        while last.weekday() != wd:
            last -= timedelta(days=1)
        if last.normalize() > day.normalize():
            return last.normalize() + timedelta(hours=15, minutes=30)
        d = (d + pd.offsets.MonthBegin(1)).normalize()
    raise ValueError(day)


def trades(name: str) -> pd.DataFrame:
    D = S.load(name)
    e, side = S.T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], K, W0, W1)
    rows = []
    o, h, lo, c = D["o"], D["h"], D["lo"], D["c"]
    for d in np.flatnonzero((e >= 0) & (e < D["de"])):
        ei, s = int(e[d]), float(side[d])
        entry, sp = o[ei], o[ei] - s * STOP * D["atr"][d]
        xi, px = int(D["de"][d] - 1), None
        for i in range(ei, xi + 1):
            if (s > 0 and lo[i] <= sp) or (s < 0 and h[i] >= sp):
                px, xi = ((min(o[i], sp) if s > 0 else max(o[i], sp)) if i > ei else sp), i
                break
        if px is None:
            px = c[xi]
        day = pd.Timestamp(D["dates"][d])
        rows.append({"day": day, "side": s, "entry": entry, "exit": px,
                     "t_in": day + timedelta(minutes=int(D["mod"][ei])),
                     "t_out": day + timedelta(minutes=int(D["mod"][xi]) + 5),
                     "pts": s * (px - entry) - S.COST_PCT / 100 * entry})
    t = pd.DataFrame(rows)
    vix = ra.read5("INDIAVIX_NSE_INDEX")["close"]
    vix.index = vix.index.tz_convert("Asia/Kolkata").tz_localize(None)
    vix = vix[vix > 5]
    t["vix"] = [vix.asof(x) for x in t.t_in]
    sp_ = SPEC[name]
    for slip in SLIPS:
        out = []
        for r in t.itertuples():
            call = r.side > 0
            k = round(r.entry / sp_["step"]) * sp_["step"]
            exp = monthly_expiry_after(r.day)
            v = (r.vix if r.vix == r.vix else 14.0) / 100 * IV_SCALE
            y = 365 * 86400
            b = bs(r.entry, k, (exp - r.t_in).total_seconds() / y, v, call) * (1 + slip)
            s_ = bs(r.exit, k, (exp - r.t_out).total_seconds() / y, v, call) * (1 - slip)
            stt = 0.0015 if r.day >= pd.Timestamp("2026-04-01") else 0.001
            out.append((s_ - b) * sp_["lot"] - 40 - stt * s_ * sp_["lot"] - 0.00035 * (b + s_) * sp_["lot"])
        t[f"opt_{int(slip * 100)}"] = out
    t["pts_rs"] = t.pts * sp_["lot"]
    return t


def pf(x):
    lo = -x[x < 0].sum()
    return round(x[x > 0].sum() / lo, 2) if lo else np.inf


def table(t: pd.DataFrame, key) -> pd.DataFrame:
    g = t.groupby(key)
    return pd.DataFrame({"trades": g.size(), "win%": g.pts.apply(lambda x: round((x > 0).mean() * 100)),
                         "PF": g.pts.apply(pf), "index_pts": g.pts.sum().round(0),
                         "opt_Rs_1%": g.opt_1.sum().round(0), "opt_Rs_3%": g.opt_3.sum().round(0)})


def main() -> None:
    first = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2024-01")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    for name in SPEC:
        t = trades(name)
        t.to_pickle(HERE / "out" / f"monthwise_{name}.pkl")
        m = t[t.day >= first]
        print(f"\n=== {name}  (lot {SPEC[name]['lot']}, ATM monthly option, IV = VIX x {IV_SCALE})")
        print(table(m, m.day.dt.strftime("%Y-%m")).to_string())
        tot = table(m.assign(all="total"), "all")
        print(tot.to_string(header=False))
        print("by year (all data):")
        print(table(t, t.day.dt.year).to_string())


if __name__ == "__main__":
    main()

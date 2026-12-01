"""Base pick vs the PF-improved pick, BANKNIFTY 1m, cost 10 pts (2026-12-01).

base : check_win50.PICK (stop 1.5R, lock +0.75R -> +0.25R)
new  : + box at least 1.08 x ATR tall, stop 2.0R, time stop: exit at the close
       of bar 30 if the best move is still under +0.1R
new+ : new + skip when the close is more than 6.8 ATR against yesterday's close

Run: uv run python backtesting/bnf_cluster_1m/compare_pf.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import check_win50 as C
import research as R
import research_pf as RP

COST = 10.0
LOT = C.LOT

VARIANTS = {
    "base": dict(box_atr_lo=None, pc_side=None, ex=(1.5, 0.75, 0.25, 0, 0.0, 0.0, 0.0)),
    "new": dict(box_atr_lo=1.08, pc_side=None, ex=(2.0, 0.75, 0.25, 30, 0.1, 0.0, 0.0)),
    "new+": dict(box_atr_lo=1.08, pc_side=-6.81, ex=(2.0, 0.75, 0.25, 30, 0.1, 0.0, 0.0)),
}


def trades(B, t, F, v):
    P = C.PICK
    keep = ((t["wick"] <= P["wick"]) & (t["bar_atr"] >= P["bar_atr"]) & (t["daypos"] >= P["daypos"])
            & (t["box_atr"] <= P["box_atr"]) & (t["vix"] > P["vix"]))
    if v["box_atr_lo"] is not None:
        keep &= t["box_atr"] >= v["box_atr_lo"]
    if v["pc_side"] is not None:
        keep &= F["pc_side"] >= v["pc_side"]
    ex = np.array([v["ex"]], float)
    g, xb = RP.simulate(t["ci"], t["cd"], t["cbh"], t["cbl"], B["day"], B["mins"], B["o"], B["h"], B["l"],
                        B["c"], B["atr"], ex, R.SQUARE_OFF, R.MAX_RISK_ATR)
    cday, emin = B["day"][t["ci"]], B["mins"][t["ci"] + 1]
    take = R.select(t["ci"], t["cs"], cday, emin, keep, xb[0], 2, P["entry_to"])
    ci = t["ci"][take]
    return pd.DataFrame({
        "date": pd.to_datetime(B["days"][cday[take]]),
        "entry_time": B["idx"][ci + 1], "exit_time": B["idx"][xb[0][take]],
        "dir": np.where(t["cd"][take] == 1, "long", "short"),
        "entry": B["o"][ci + 1], "gross": g[0][take], "net": g[0][take] - COST,
    })


def block(df, sessions):
    n = df.net
    curve = n.cumsum()
    return {"trades": len(df), "per_wk": round(len(df) / (sessions / 5), 2),
            "win%": round(100 * (n > 0).mean(), 1) if len(df) else np.nan,
            "PF": round(R.pf(n), 2) if len(df) else np.nan, "net_pts": round(n.sum()),
            "Rs/lot": round(n.sum() * LOT), "avg_win": round(n[n > 0].mean(), 1) if (n > 0).any() else np.nan,
            "avg_loss": round(n[n <= 0].mean(), 1) if (n <= 0).any() else np.nan,
            "maxDD": round(float((curve - curve.cummax()).min())) if len(df) else 0}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    B = C.setup()
    t = C.cands(B, C.PICK["box"])
    F = RP.features(B, t)
    days = pd.Series(pd.to_datetime(B["days"]))
    T = {k: trades(B, t, F, v) for k, v in VARIANTS.items()}
    print(f"cost {COST} pts a trade, 1 lot = {LOT}\n\nfull period 2020-10..2026-11:")
    print(pd.DataFrame([{"rule": k, **block(df, len(days))} for k, df in T.items()]).to_string(index=False))
    print("\nby year, PF (win%):")
    rows = []
    for y in sorted(days.dt.year.unique()):
        r = {"year": y}
        for k, df in T.items():
            g = df[df.date.dt.year == y]
            r[k] = f"{R.pf(g.net):.2f} ({100 * (g.net > 0).mean():.0f}%) n={len(g)}"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    for k in ("base", "new", "new+"):
        df = T[k][T[k].date.dt.year == 2026]
        d26 = days[days.dt.year == 2026]
        rows = []
        for m in range(1, 12):
            rows.append({"month": pd.Timestamp(2026, m, 1).strftime("%b"),
                         **block(df[df.date.dt.month == m], (d26.dt.month == m).sum())})
        rows.append({"month": "TOTAL", **block(df, len(d26))})
        print(f"\n2026 by month - {k}:")
        print(pd.DataFrame(rows).drop(columns=["per_wk"]).to_string(index=False))
        df.to_csv(R.OUT / f"trades_2026_{k.replace('+', 'plus')}_cost10.csv", index=False)

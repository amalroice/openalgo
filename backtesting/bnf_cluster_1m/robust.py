"""Robustness of the region research.py found (BANKNIFTY, 2026-12-01).

Rule sets checked across neighbouring timeframes and box sizes, per year and
at higher costs:
    A: wick <= 0.35 of bar, bar range >= 1.0 ATR, day position >= 0.7,
       box <= 2 ATR, VIX > 13, entries to 12:30
    B: zero wick (user rule), bar >= 0.75 ATR, day position >= 0.7,
       box <= 2 ATR, VIX > 13, entries to 14:30
Exit: trail 0.3% behind the best price in 0.1% steps (EXITS id 1).

Run: uv run python backtesting/bnf_cluster_1m/robust.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import research as R

R.TFS = (2, 3, 4, 5)
R.BOXES = (0.0012, 0.0015, 0.0018, 0.0020, 0.0025)
RULES = {
    "A": dict(wick=0.35, bar_atr=1.0, daypos=0.7, box_atr=2.0, vix=13.0, entry_to=12 * 60 + 30),
    "B": dict(wick=0.0, bar_atr=0.75, daypos=0.7, box_atr=2.0, vix=13.0, entry_to=14 * 60 + 30),
}
EXIT = 1


def trades(t, rule, ex=EXIT):
    keep = (
        (t["wick"] <= rule["wick"])
        & (t["bar_atr"] >= rule["bar_atr"])
        & (t["daypos"] >= rule["daypos"])
        & (t["box_atr"] <= rule["box_atr"])
        & (t["vix"] > rule["vix"])
    )
    take = R.select(t["i"], t["start"], t["day"], t["emin"], keep, t["xbar"][ex], 2, rule["entry_to"])
    return pd.DataFrame(
        {
            "date": pd.to_datetime(t["date"][take]),
            "entry_time": t["entry_time"][take],
            "dir": np.where(t["dir"][take] == 1, "long", "short"),
            "gross": t["gross"][ex][take],
            "risk": t["risk"][take],
        }
    )


if __name__ == "__main__":
    b1 = R.load_1m()
    v = pd.read_parquet(R.VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)
    cands = R.build(b1, v)
    pd.to_pickle(cands, R.OUT / "cands_robust.pkl")
    weeks = len({d for t in cands.values() for d in t["date"]}) / 5
    for name, rule in RULES.items():
        print(f"\n=== rule {name}: {rule}  (PF at 10 pts cost; IS 2020-23 / OOS 2024-26)")
        grid = []
        for (tf, box), t in cands.items():
            tr = trades(t, rule)
            net = tr.gross - 10
            oos = tr.date.dt.date >= R.OOS_FROM
            grid.append(
                {"tf": tf, "box%": box * 100, "n": len(tr), "wk": round(len(tr) / weeks, 2),
                 "win%": round(100 * (net > 0).mean(), 1), "PF": round(R.pf(net), 2),
                 "IS": round(R.pf(net[~oos]), 2), "OOS": round(R.pf(net[oos]), 2),
                 "PF@15": round(R.pf(tr.gross - 15), 2), "net": round(net.sum())}
            )
        g = pd.DataFrame(grid)
        print(g.pivot(index="tf", columns="box%", values="PF").to_string())
        print(g.to_string(index=False))
    # year by year for the centre cell
    for name, rule in RULES.items():
        tr = trades(cands[(3, 0.0015)], rule)
        tr["net"] = tr.gross - 10
        tr["R"] = tr.net / tr.risk
        y = tr.groupby(tr.date.dt.year).agg(
            n=("net", "size"), win=("net", lambda x: round(100 * (x > 0).mean(), 1)),
            PF=("net", lambda x: round(R.pf(x), 2)), net=("net", "sum"))
        print(f"\nrule {name}, 3m 0.15%, by year:\n{y.round(0).to_string()}")
        print("by side:", tr.groupby("dir").net.agg(["size", "sum", lambda x: round(R.pf(x), 2)]).to_string())
        print("avg risk pts", round(tr.risk.mean(), 1), "avg R", round(tr.R.mean(), 3))
        for ex in R.EXITS:
            t2 = trades(cands[(3, 0.0015)], rule, ex)
            print(f"  exit {R.EXITS[ex][0]:<34} PF {R.pf(t2.gross - 10):.2f} win {(t2.gross > 10).mean() * 100:.1f}%")
        tr.to_csv(R.OUT / f"trades_3m_0.15_rule{name}.csv", index=False)

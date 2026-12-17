"""Stress test of the finalists from straddle_adjust.py: levels, costs, IV, skew, years, expiry days.

Run: uv run python backtesting/vix_straddle/straddle_adjust_check.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import straddle_adjust as A

RULES = {"live, no adjustment": {}, "user: 1.5x -> match": dict(trig="ratio", lvl=1.5, act="out", n=1),
         "cut move 0.5E": dict(trig="move", lvl=0.5, act="cut", n=1), "cut move 0.6E": dict(trig="move", lvl=0.6, act="cut", n=1),
         "cut leg 1.75x": dict(trig="leg", lvl=1.75, act="cut", n=1), "cut delta 0.4": dict(trig="delta", lvl=0.4, act="cut", n=1)}
Y2 = pd.Timestamp("2024-12-17")


def line(r):
    s = A.st(r)
    return f"{s['net']:9,} PF {s['PF']:4.2f} win {s['win']:4.1f} DD {s['DD']:8,} worst {s['worst']:7,}"


def main():
    D = A.SV.prepare()
    G = A.grid(D)
    res = {k: A.run(G, **v) for k, v in RULES.items()}
    base = res["live, no adjustment"]
    print("ALL / LAST 2Y")
    for k, t in res.items():
        d = t.rs - base.rs
        print(f"{k:22s} {line(t.rs)} t {A.tstat(d):5.2f} | 2y {line(t.rs[t.index >= Y2])} t {A.tstat(d[d.index >= Y2]):5.2f}")
    print("\nLEVELS: cut on move, range kept: full / check 2023+ / 2y")
    for x in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        t = A.run(G, trig="move", lvl=x, act="cut", n=1)
        print(f"  {x:.2f} adj {100 * (t.adj > 0).mean():2.0f}%  {line(t.rs)} | {line(t.rs[t.index >= A.SPLIT])} | {line(t.rs[t.index >= Y2])}")
    print("\nSTRESS: full / 2y")
    for lab, gk, slip in (("slip 0.5", {}, 0.5), ("slip 2", {}, 2.0), ("IV x0.9", {"sc": 0.9}, 1.0), ("IV x1.1", {"sc": 1.1}, 1.0),
                          ("skew 10%", {"skew": 0.1}, 1.0)):
        g = A.grid(D, **gk) if gk else G
        print(" ", lab)
        for k, v in RULES.items():
            t = A.run(g, slip=slip, **v)
            print(f"    {k:22s} {line(t.rs)} | {line(t.rs[t.index >= Y2])}")
    print("\nBY YEAR\n", pd.DataFrame({k: t.rs.groupby(t.index.year).sum().round() for k, t in res.items()}).to_string())
    ex = pd.Series([g["q"]["exp"] for g in G], index=base.index)
    print("\nEXPIRY / OTHER net")
    for k, t in res.items():
        print(f"  {k:22s} {t.rs[ex].sum():9,.0f} {t.rs[~ex].sum():9,.0f}")
    t = res["cut move 0.5E"]
    hit = t.adj > 0
    d = (t.rs - base.rs)[hit]
    print(f"\ncut 0.5E, the {hit.sum()} adjusted days: live {base.rs[hit].sum():,.0f} -> {t.rs[hit].sum():,.0f}; better on "
          f"{100 * (d > 0).mean():.0f}% of them, mean gain {d[d > 0].mean():,.0f}, mean loss {d[d < 0].mean():,.0f}, worst {d.min():,.0f}; "
          f"top 10 days give {d.nlargest(10).sum():,.0f}")
    print("\nDEC 2026\n", pd.DataFrame({k: t.rs[t.index >= "2026-12-01"].round() for k, t in res.items()}).to_string())


if __name__ == "__main__":
    main()

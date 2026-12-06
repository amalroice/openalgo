"""Deep check of the cross-index edge found by search.py / score.py: afternoon trend-day.

Rule: the first 5m candle closing 12:00-15:00 whose close is >= K x ATR14 (mean daily range) away from
the 09:15 open -> enter WITH the move at the next open, stop S x ATR, no target, exit 15:15.
Checks: year by year, cost x2, the opposite direction (control), a +-1 step parameter grid,
daily P&L correlation across indices and with the NIFTY trend-day paper strategy (10:45-14:00, k0.7 s0.4).

Run: uv run python backtesting/new_indices/candidate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import search as S  # noqa: E402

K, STOP, W0, W1 = 0.5, 0.3, 720, 900
NAMES = ("NIFTYNXT50", "FINNIFTY", "MIDCPNIFTY", "NIFTY", "BANKNIFTY", "SENSEX")


def run(D, k=K, s=STOP, w0=W0, w1=W1, flip=False, cost=S.COST_PCT):
    e, side = S.T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], k, w0, w1)
    days = np.flatnonzero((e >= 0) & (e < D["de"]))
    e, side = e[days], side[days] * (-1 if flip else 1)
    sp = D["o"][e] - side * s * D["atr"][days]
    p = S.X.sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side.astype(float), sp,
                np.full(len(e), np.nan), (D["de"][days] - 1).astype(np.int64), 0.0) - cost
    return pd.Series(p, index=pd.to_datetime(D["dates"][days]))


def pf(x):
    lo = -x[x < 0].sum()
    return round(x[x > 0].sum() / lo, 2) if lo else np.inf


def main() -> None:
    pd.set_option("display.width", 250)
    data = {n: S.load(n) for n in NAMES}
    res = {n: run(D) for n, D in data.items()}
    rows = []
    for n, p in res.items():
        y = p.index.year
        r = {"index": n}
        for yr in range(2016, 2027):
            q = p[y == yr]
            r[str(yr)] = pf(q) if len(q) >= 10 else np.nan
        tr, te = p[y <= 2023], p[y >= 2024]
        wk = lambda q: len(q) / (len(pd.bdate_range(q.index.min(), q.index.max())) / 5)  # noqa: E731
        r.update(win=round((p > 0).mean() * 100, 1), tr_pf=pf(tr), te_pf=pf(te), per_wk=round(wk(p), 2),
                 avg_pct=round(p.mean(), 3), te_cost2=pf(run(data[n], cost=2 * S.COST_PCT)[lambda s: s.index.year >= 2024]),
                 te_flip=pf(run(data[n], flip=True)[lambda s: s.index.year >= 2024]))
        rows.append(r)
    print("PF by year, then win%, train/test PF, trades/week, avg % a trade, test PF at 2x cost, test PF of the OPPOSITE trade")
    print(pd.DataFrame(rows).to_string(index=False))
    # parameter neighbourhood on the three new indices, test period
    print("\nneighbourhood, test PF 2024-26 (NXT50 / FIN / MIDCP)")
    for k in (0.4, 0.5, 0.6):
        line = []
        for s in (0.2, 0.3, 0.4):
            v = [pf(run(data[n], k=k, s=s)[lambda q: q.index.year >= 2024]) for n in NAMES[:3]]
            line.append(f"k{k} s{s}: " + "/".join(f"{x:.2f}" for x in v))
        print("  " + "   ".join(line))
    # correlation of daily P&L
    daily = pd.DataFrame({n: p.groupby(p.index).sum() for n, p in res.items()}).fillna(0.0)
    nt = run(data["NIFTY"], k=0.7, s=0.4, w0=645, w1=840)
    daily["NIFTY_trendday_live"] = nt.groupby(nt.index).sum().reindex(daily.index).fillna(0.0)
    print("\ndaily P&L correlation (days with any trade), 2016-2026")
    print(daily.corr().round(2).to_string())
    both = pd.DataFrame({n: res[n] for n in NAMES[:3]})
    same = both.dropna()
    print(f"\ndays all three new indices trade: {len(same)}; same direction share computed from signs")
    {n: np.sign(run(data[n], cost=0.0) + 1e-12) for n in NAMES[:3]}
    print("  (P&L signs agree on", round((np.sign(same).nunique(axis=1) == 1).mean() * 100, 1), "% of those days)")
    # combined 3-index book, equal % risk
    book = pd.concat([res[n] for n in NAMES[:3]])
    for lab, q in (("2016-23", book[book.index.year <= 2023]), ("2024-26", book[book.index.year >= 2024]),
                   ("2026", book[book.index.year == 2026])):
        wks = len(pd.bdate_range(q.index.min(), q.index.max())) / 5
        print(f"3-index book {lab}: {len(q)} trades, {len(q) / wks:.1f}/wk, win {(q > 0).mean() * 100:.1f}%, PF {pf(q)}")
    pd.concat(dict(res.items())).to_pickle(HERE / "out" / "candidate_trades.pkl")


if __name__ == "__main__":
    main()

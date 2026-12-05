"""Trend-day momentum on NIFTY / SENSEX / BANKNIFTY: the FIRST 5m close between START and END whose
distance from the 09:15 open reaches k x ATR (14-day mean daily range) -> enter with the move at the
next bar's open; stop s x ATR; target none or R; exit 15:15. One trade a day.
Same fills and point costs as index_ideas.py. Train 2016-2023, test 2024-2026.

Run:  uv run python backtesting/index_intraday/trend_day.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index_ideas as X  # noqa: E402

T0 = np.datetime64("2024-01-01")


@nb.njit(cache=True)
def first_cross(c, o, ds, de, mod, atr, k, w0, w1):
    n = len(ds)
    e = np.full(n, -1, np.int64)
    side = np.zeros(n)
    for d in range(n):
        if atr[d] != atr[d]:
            continue
        o0 = o[ds[d]]
        for i in range(ds[d], de[d] - 1):
            if mod[i] + 5 < w0:          # bar must close at or after w0
                continue
            if mod[i] + 5 > w1:
                break
            mv = c[i] - o0
            if abs(mv) >= k * atr[d]:
                e[d], side[d] = i + 1, np.sign(mv)
                break
    return e, side


def run(D, k, s, tg, w0, w1):
    e, side = first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], k, w0, w1)
    days = np.flatnonzero(e >= 0)
    e, side = e[days], side[days]
    sd = s * D["atr"][days]
    tp = X.tgt_price(D["o"][e], side, sd, tg)
    p = X.sim(D["o"], D["h"], D["lo"], D["c"], e, side, D["o"][e] - side * sd, np.asarray(tp, float),
              (D["de"][days] - 1).astype(np.int64), X.COST_PTS[D["name"]])
    return D["dates"][days], side, p


def main() -> None:
    rows = []
    for name in ("NIFTY", "SENSEX", "BANKNIFTY"):
        D = X.load(name)
        te_day = D["dates"] >= T0
        wk_tr, wk_te = (~te_day).sum() / 5, te_day.sum() / 5
        for k, s, tg, (w0, w1) in itertools.product((0.3, 0.4, 0.5, 0.6, 0.7), (0.2, 0.3, 0.4, 0.5),
                                                    ("none", "R1", "R2", "R3"),
                                                    ((645, 840), (615, 840), (645, 900), (720, 900))):
            dates, _side, p = run(D, k, s, tg, w0, w1)
            te = dates >= T0
            a, b = p[~te], p[te]
            rows.append({"name": name, "k": k, "stop": s, "tgt": tg, "win": f"{w0 // 60:02d}{w0 % 60:02d}-"
                         f"{w1 // 60:02d}{w1 % 60:02d}", "tr_n": len(a), "tr_win": (a > 0).mean() * 100,
                         "tr_pf": X.pf(a), "tr_tpw": len(a) / wk_tr, "te_n": len(b), "te_win": (b > 0).mean() * 100,
                         "te_pf": X.pf(b), "te_tpw": len(b) / wk_te, "all_pf": X.pf(p)})
    df = pd.DataFrame(rows).round(2)
    df.to_csv(HERE / "out" / "trend_day.csv", index=False)
    pd.set_option("display.width", 250)
    for name in ("NIFTY", "SENSEX", "BANKNIFTY"):
        q = df[df.name == name]
        sys.stdout.write(f"\n=== {name}: share of {len(q)} settings with PF > 1 in train {(q.tr_pf > 1).mean():.0%}, "
                         f"test {(q.te_pf > 1).mean():.0%}, both > 1.2 {((q.tr_pf > 1.2) & (q.te_pf > 1.2)).mean():.0%}\n")
        sys.stdout.write("best 8 by TRAIN PF with >= 1.5 trades/week in train:\n")
        sys.stdout.write(q[q.tr_tpw >= 1.5].sort_values("tr_pf", ascending=False).head(8).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

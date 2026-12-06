"""Smart money as a FILTER on the afternoon momentum trade (market entry unchanged).

Tags on each momentum trade, using only bars up to the signal candle:
  sweep    the day first took the OPPOSITE side's liquidity: long needs day low < previous day low
           (sell-side sweep), short needs day high > previous day high
  manip    ICT AMD "manipulation": before the signal the day moved >= 0.2 ATR AGAINST the trade from the open
  fvg_pre  a same-direction fair value gap with a displacement body >= 0.06 ATR formed 09:30..signal
  pd_disc  premium / discount: long entries below the previous day's midpoint, shorts above it
Each tag: PF of trades WITH it vs WITHOUT it, train 2016-23 / test 2024-26, per index.

Run: uv run python backtesting/new_indices/combo_filter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import search as S  # noqa: E402
from combo import NAMES, STOP, W0, W1, K, pf  # noqa: E402


def main() -> None:
    out = []
    for name in NAMES:
        D = S.load(name)
        e, side = S.T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], K, W0, W1)
        days = np.flatnonzero((e >= 0) & (e < D["de"]))
        e, side = e[days], side[days]
        sp = D["o"][e] - side * STOP * D["atr"][days]
        p = S.X.sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side.astype(float), sp,
                    np.full(len(e), np.nan), (D["de"][days] - 1).astype(np.int64), 0.0) - S.COST_PCT
        tags = {"sweep": [], "manip": [], "fvg_pre": [], "pd_disc": []}
        for k, d in enumerate(days):
            i0, i1, s, a = D["ds"][d], e[k], side[k], D["atr"][d]
            lo_, hi_ = D["lo"][i0:i1].min(), D["h"][i0:i1].max()
            op = D["o"][i0]
            tags["sweep"].append((lo_ < D["pdl"][d]) if s > 0 else (hi_ > D["pdh"][d]))
            tags["manip"].append(((op - lo_) if s > 0 else (hi_ - op)) >= 0.2 * a)
            f = False
            for i in range(i0 + 3, i1):
                if D["mod"][i] < 570:
                    continue
                body = abs(D["c"][i - 1] - D["o"][i - 1])
                if body < 0.06 * a:
                    continue
                if s > 0 and D["lo"][i] > D["h"][i - 2] and D["c"][i - 1] > D["o"][i - 1]:
                    f = True
                if s < 0 and D["h"][i] < D["lo"][i - 2] and D["c"][i - 1] < D["o"][i - 1]:
                    f = True
            tags["fvg_pre"].append(f)
            mid = (D["pdh"][d] + D["pdl"][d]) / 2
            tags["pd_disc"].append((D["o"][i1] < mid) if s > 0 else (D["o"][i1] > mid))
        ser = pd.Series(p, index=pd.to_datetime(D["dates"][days]))
        y = ser.index.year
        for t, v in tags.items():
            v = np.array(v)
            r = {"index": name, "tag": t, "share": round(v.mean(), 2)}
            for lab, m in (("tr", y <= 2023), ("te", y >= 2024)):
                r[f"{lab}_with"] = pf(ser[m & v])
                r[f"{lab}_without"] = pf(ser[m & ~v])
            r["helps_both"] = (r["tr_with"] > r["tr_without"]) and (r["te_with"] > r["te_without"])
            out.append(r)
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\nindices where the tag improves PF in BOTH periods:")
    print(df.groupby("tag").helps_both.sum().to_string())


if __name__ == "__main__":
    main()

"""LONG straddle on the days the short straddle's day filter skips.

Skipped day: yesterday's NIFTY high-low > 1.6 x E or the 09:15 candle > 0.4 x E (E = open x VIX /
100 / sqrt(252)). On those days BUY the ATM CE + PE (nearest weekly) at 09:20 and sell:
  hold      at 15:15
  tp 1.0 E  when NIFTY leaves open +/- 1.0 E (the move the long straddle wants), else 15:15
  tp 1.5 E  same at 1.5 E
Same modelled options as straddle_bt.py; costs mirrored (buy at model + slip, sell at model - slip).
Both clocks, 2016-10..2026-12.

Run: uv run python backtesting/vix_straddle/long_straddle_skipdays.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "2016-10-01", "2026-12-04", "trading"]
import straddle_bt as S  # noqa: E402

bars = S.C.spot_bars("NIFTY")
vix = S.C.vix_series()
vix = vix[(vix > 5) & (vix < 100)]
vixn = vix.copy()
vixn.index = vixn.index.tz_convert("Asia/Kolkata").tz_localize(None)


class V:
    @staticmethod
    def asof(t):
        t = pd.Timestamp(t)
        return vixn.asof(t.tz_localize(None) if t.tz is not None else t)


S.TRADING.update(set(bars.index.date))
sel = bars[bars.index.tz_localize(None) >= S.START]
days = list(sel.groupby(sel.index.date))
flags = pd.read_pickle(HERE / "straddle_long_days.pkl")[["prev_rngE", "bar1E"]]
skip = (flags.prev_rngE > 1.6) | (flags.bar1E > 0.4)


def long_rs(t):
    buy, sell = t.prem_in + 2 * S.SLIP, (t.prem_out - 2 * S.SLIP).clip(lower=0.05)
    stt = np.where(t.day >= pd.Timestamp("2026-04-01"), 0.0015, 0.001)
    return (sell - buy) * S.LOT - 80 - stt * sell * S.LOT - 0.00035 * (buy + sell) * S.LOT


def pf(x):
    lo = -x[x < 0].sum()
    return x[x > 0].sum() / lo if lo else np.inf


def line(x):
    x = x.sort_index()
    dd = (x.cumsum() - x.cumsum().cummax()).min() if len(x) else 0
    return f"{len(x):4d} win {100 * (x > 0).mean():4.1f}% PF {pf(x):4.2f} net {x.sum():9,.0f} maxDD {dd:9,.0f}"


out = {}
for clock in ("trading", "calendar"):
    S.CLOCK = clock
    for lbl, m in (("hold to 15:15", None), ("tp 1.0 E", 1.0), ("tp 1.5 E", 1.5)):
        t = S.run(days, V, S.TRADING, m=m)
        t = t.set_index("day")
        t["long_rs"] = long_rs(t.reset_index()).to_numpy()
        t["skip"] = skip.reindex(t.index).fillna(False).to_numpy()
        out[(clock, lbl)] = t
pd.to_pickle(out, HERE / "out_long_straddle.pkl")
for clock in ("trading", "calendar"):
    print(f"\n=== {clock} clock: LONG straddle")
    for per, lo, hi in (("2016-10..2024-11", "2016-10-01", "2024-12-06"), ("2024-12..2026-12", "2024-12-06", "2027-01-01"),
                        ("2026", "2026-01-01", "2027-01-01")):
        print(f"  --- {per}")
        for lbl in ("hold to 15:15", "tp 1.0 E", "tp 1.5 E"):
            t = out[(clock, lbl)]
            t = t[(t.index >= lo) & (t.index < hi)]
            print(f"    {lbl:14s} skipped days  {line(t.long_rs[t.skip])}")
            print(f"    {lbl:14s} other days    {line(t.long_rs[~t.skip])}")
t = out[("trading", "tp 1.0 E")]
t = t[t.skip & (t.index >= "2026-01-01")]
print("\n2026 monthwise, LONG straddle on skipped days, tp 1.0 E, trading clock")
for m, g in t.groupby(t.index.strftime("%Y-%m")):
    print(f"  {m} {line(g.long_rs)}")

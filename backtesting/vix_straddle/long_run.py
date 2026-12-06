"""Chosen straddle rule (range 1.0 E + premium 25%) over 2016-10..2026-12, trading-time clock, for
out-of-sample checks of any October fix. Saves out_long_trading.pkl.

Run: uv run python backtesting/vix_straddle/long_run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "2016-10-01", "2026-12-04", "trading"]
import straddle_bt as S  # noqa: E402

S.CLOCK = "trading"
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
t = S.run(list(sel.groupby(sel.index.date)), V, S.TRADING, m=1.0, prem=0.25)
t.to_pickle(HERE / "out_long_trading.pkl")
print(len(t), t.rs.sum())

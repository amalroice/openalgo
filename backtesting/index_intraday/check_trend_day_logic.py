"""Replay strategies/examples/nifty_trend_day.py's pure functions (atr_before, first_signal,
stop_price) day by day over NIFTY 5m 2016-2026 and compare with trend_day.run().

Run:  uv run python backtesting/index_intraday/check_trend_day_logic.py
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index_ideas as X  # noqa: E402
import trend_day as T  # noqa: E402

spec = importlib.util.spec_from_file_location("td", HERE.parents[1] / "strategies/examples/nifty_trend_day.py")
TD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TD)


def main() -> None:
    raw = pd.read_parquet(X.DATA / "NIFTY_NSE_INDEX.parquet")
    raw.index = pd.to_datetime(raw.index)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    D = X.load("NIFTY")
    pos = {pd.Timestamp(d).date(): k for k, d in enumerate(D["dates"])}
    days, es, sides, sps = [], [], [], []
    dates = sorted(set(raw.index.date))
    for today in dates:
        lo = pd.Timestamp(today - timedelta(days=TD.HISTORY_DAYS), tz=raw.index.tz)
        frame = raw[(raw.index >= lo) & (raw.index < pd.Timestamp(today + timedelta(days=1), tz=raw.index.tz))]
        atr = TD.atr_before(frame, today)
        if atr is None:
            continue
        bars = TD.session_bars(frame)
        bars = bars[bars.index.date == today]
        sig = TD.first_signal(bars, atr)
        if sig is None:
            continue
        ts, side, _close = sig
        k = pos[today]
        e = D["ds"][k] + int(np.flatnonzero(bars.index == ts)[0]) + 1
        if e >= D["de"][k]:
            continue
        days.append(k)
        es.append(e)
        sides.append(float(side))
        sps.append(TD.stop_price(D["o"][e], side, atr))
    e = np.array(es, np.int64)
    p = X.sim(D["o"], D["h"], D["lo"], D["c"], e, np.array(sides), np.array(sps), np.full(len(e), np.nan),
              (D["de"][days] - 1).astype(np.int64), X.COST_PTS["NIFTY"])
    rd, rside, rp = T.run(D, TD.MOVE_ATR, TD.STOP_ATR, "none", 645, 840)
    mine = pd.Series(p, index=pd.to_datetime(D["dates"][days]))
    ref = pd.Series(rp, index=pd.to_datetime(rd))
    both = mine.index.intersection(ref.index)
    same = int(np.isclose(mine[both], ref[both]).sum())
    print(f"script replay {len(mine)} trades, backtest {len(ref)}, same days {len(both)}, identical P&L {same}")
    print("only script:", list(mine.index.difference(ref.index).date[:5]), " only backtest:",
          list(ref.index.difference(mine.index).date[:5]))
    for lab, q in (("2016-23", mine[mine.index < "2024"]), ("2024-26", mine[mine.index >= "2024"]), ("all", mine)):
        print(f"  {lab:8s} n {len(q):4d} win {(q > 0).mean() * 100:4.1f}% PF {X.pf(q.to_numpy()):.2f}")


if __name__ == "__main__":
    main()

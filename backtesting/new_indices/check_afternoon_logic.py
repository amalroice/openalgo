"""Replay strategies/examples/afternoon_momentum_nxt50_midcp.py's pure functions (atr_before, first_signal,
stop_price) day by day over the stored 5m data and compare with the backtest (search.load + first_cross).

Run: uv run python backtesting/new_indices/check_afternoon_logic.py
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
import search as S  # noqa: E402

spec = importlib.util.spec_from_file_location("am", HERE.parents[1] / "strategies/examples/afternoon_momentum_nxt50_midcp.py")
AM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AM)


def main() -> None:
    for name in AM.INDICES:
        raw = pd.read_parquet(S.NEW[name])
        raw.index = pd.to_datetime(raw.index)
        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
        D = S.load(name)
        e, side = S.T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], AM.MOVE_ATR, 720, 900)
        ref = {pd.Timestamp(D["dates"][d]).date(): (int(side[d]), int(D["mod"][e[d] - 1]))
               for d in np.flatnonzero((e >= 0) & (e < D["de"]))}
        mine = {}
        days = sorted(set(raw.index.date))
        for today in days[20:]:
            lo = pd.Timestamp(today - timedelta(days=AM.HISTORY_DAYS), tz=raw.index.tz)
            frame = raw[(raw.index >= lo) & (raw.index < pd.Timestamp(today + timedelta(days=1), tz=raw.index.tz))]
            atr = AM.atr_before(frame, today)
            if atr is None:
                continue
            bars = AM.session_bars(frame)
            sig = AM.first_signal(bars[bars.index.date == today], atr)
            if sig is not None:
                ts, sd, _ = sig
                mine[today] = (sd, ts.hour * 60 + ts.minute)
        common = set(mine) & set(ref)
        same = sum(mine[d] == ref[d] for d in common)
        print(f"{name}: script {len(mine)} signals, backtest {len(ref)}, same day {len(common)}, "
              f"same side+bar {same} ({same / max(len(ref), 1) * 100:.1f}% of backtest)")
        diff = sorted(set(mine) ^ set(ref))
        print("  first days in only one:", diff[:6])


if __name__ == "__main__":
    main()

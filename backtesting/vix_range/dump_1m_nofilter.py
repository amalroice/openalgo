"""BANKNIFTY 1m cluster replay with all filters OFF (VIX band, 0.6% moved rule, box/bar ATR, day position), logging what the VIX-range
filter needs (entry price, box, ATR, day high/low so far at the signal).

Run: uv run python backtesting/vix_range/dump_1m_nofilter.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bnf_cluster_1m"))
sys.argv = sys.argv[:1]
import replay_script as RS  # noqa: E402
from research import VIX, load_1m  # noqa: E402

S = RS.S
S.VIX_MIN = -1.0
S.VIX_MAX = float("inf")
S.MAX_PRIOR_MOVE_PCT = None
S.MIN_BOX_ATR = 0.0
S.MAX_BOX_ATR = float("inf")
S.MIN_BAR_ATR = 0.0
S.MIN_DAY_POSITION = -1.0
b1 = load_1m()
info = {}
_orig = S.open_position


def open_logged(client, state, sig, stamp, close, atr, *a, **k):
    day = b1[b1.index.date == stamp.date()]
    so = day[day.index <= stamp]
    info[pd.Timestamp(S.next_bar_start(stamp.to_pydatetime())).isoformat()] = {
        "entry": float(client.price), "box_hi": sig["high"], "box_lo": sig["low"], "atr": atr,
        "hs": float(so.high.max()), "ls": float(so.low.min()), "open": float(day.open.iloc[0]),
        "max_risk_atr": getattr(S, "MAX_INITIAL_RISK_ATR", 2.5)}
    return _orig(client, state, sig, stamp, close, atr, *a, **k)


S.open_position = open_logged
v1 = pd.read_parquet(VIX).sort_index()
v1 = v1[~v1.index.duplicated(keep="last")].close
v1.index = v1.index + pd.Timedelta(minutes=5)
first = max(b1.index[0].date(), date(2016, 1, 1))
t = RS.replay(b1, v1, first, b1.index[-1].date())
x = pd.DataFrame([info.get(pd.Timestamp(e).isoformat(), {}) for e in t.entry_time])
t = pd.concat([t.reset_index(drop=True), x], axis=1)
t["vix"] = [v1.asof(pd.Timestamp(e)) for e in t.entry_time]
t.to_pickle(HERE / "out" / "t_bnf1m_nofilter.pkl")
print(len(t), t.entry.isna().sum(), "unmatched")

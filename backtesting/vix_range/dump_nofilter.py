"""Trade lists with every non-pattern filter OFF, for the VIX-range filter backtest.

NIFTY 2-candle  : VIX floor, SMA slope, 20-pt close-past-line, 50-pt signal-bar cap OFF
BANKNIFTY CPR   : VIX 12-25 band OFF
SENSEX cluster  : VIX + breadth gate, box <= 3 ATR, bar >= 0.743 ATR, day position, 0.6% moved, close location OFF
NIFTY trend-day : has no filters (plain book)
Pattern, stops, exits, entry windows and trades/day are the live ones.

Run: uv run python backtesting/vix_range/dump_nofilter.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
BT = HERE.parent
for p in ("robustness", "futures_underlying"):
    sys.path.insert(0, str(BT / p))
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402
import engines as E  # noqa: E402

OUT = HERE / "out"
vix = C.vix_series()
nf = E.nifty(start=date(2016, 1, 1), slope_bars=None, past_pts=None, VIX_MIN=None, MAX_SIGNAL_BAR_PTS=None)
nf.to_pickle(OUT / "nf_nifty2c.pkl")
print("nifty", len(nf), flush=True)
bn = E.bnf(start=date(2016, 1, 1))
bn.to_pickle(OUT / "nf_bnfcpr.pkl")
print("bnf", len(bn), flush=True)

_load = C.ra.load


def load_off(path, name):
    m = _load(path, name)
    if name == "sx_live_fut":
        m.active_day = lambda *_a, **_k: (True, "off")
        m.BOOK_BOX_ATR_MAX = {}
        m.MIN_BAR_ATR = None
        m.MIN_DAY_POSITION = None
        m.MAX_PRIOR_MOVE_PCT = None
        m.MIN_CLOSE_LOCATION = None
    return m


C.ra.load = load_off
C.FIRST = date(2016, 1, 1)
sx = C.run_sensex(C.spot_bars("SENSEX"), vix)
sx.to_pickle(OUT / "nf_sensex.pkl")
print("sensex", len(sx), flush=True)
td = C.run_trend(C.spot_bars("NIFTY"), vix)
td.to_pickle(OUT / "nf_trend.pkl")
print("trend", len(td), flush=True)

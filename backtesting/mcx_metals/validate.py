"""Check metals_strats.py's engines reproduce the established index backtests trade for trade.

  CPR      metals_strats.cpr() on BANKNIFTY 5m  vs  robustness/engines.bnf()
  SENSEX   metals_strats.sensex() on SENSEX 5m  vs  robustness/live_vs_bt.sensex_bt()
           (VIX/breadth gate opened, 0.6% moved rule off in both: live_vs_bt lacks it)
  NIFTY    metals_strats.nifty() on the NIFTY synthetic-volume frame  vs  engines.nifty()

Gross points per trade are compared (the two sides book different costs).

Run: uv run python backtesting/mcx_metals/validate.py
"""

from __future__ import annotations

import sys
from datetime import time as dtime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metals_strats as M  # noqa: E402

sys.path.insert(0, str(M.ROOT / "backtesting/robustness"))
import engines  # noqa: E402
import live_vs_bt as LB  # noqa: E402

ra = M.ra
A, B = pd.Timestamp("2024-01-01").date(), pd.Timestamp("2026-11-12").date()


def compare(name, mine, ref, key="entry_time"):
    mine = mine.assign(k=pd.to_datetime(mine[key]).dt.tz_convert(M.IST))
    ref = ref.assign(k=pd.to_datetime(ref[key]).dt.tz_convert(M.IST))
    j = mine.merge(ref, on="k", how="outer", suffixes=("_m", "_r"), indicator=True)
    both = j[j["_merge"] == "both"]
    diff = both[(both.g_m - both.g_r).abs() > 0.01]
    print(f"{name}: mine {len(mine)} ref {len(ref)} matched {len(both)} "
          f"only-mine {(j._merge == 'left_only').sum()} only-ref {(j._merge == 'right_only').sum()} "
          f"different-result {len(diff)} | gross mine {mine.g.sum():.1f} ref {ref.g.sum():.1f}")
    bad = j[(j._merge != "both")]
    if len(bad) or len(diff):
        print(pd.concat([bad, diff]).head(10).to_string())


def index_bars(stem, a="09:15", b="15:25"):
    x = ra.read5(stem)[["open", "high", "low", "close"]].copy()
    x = x[(x.index.dayofweek < 5) & (x.index.time >= dtime(9, 15)) & (x.index.time <= dtime(15, 25))]
    x["volume"], x["seg"], x["fac"] = 0.0, 0, 1.0
    x["k"] = 1.0
    return x


# --- CPR
bn = index_bars("BANKNIFTY_NSE_INDEX")
n = bn.groupby(bn.index.date).size()
bn = bn[pd.Index(bn.index.date).isin(n[n >= 40].index)]
bn = bn[(pd.Index(bn.index.date) >= pd.Timestamp("2023-12-20").date()) & (pd.Index(bn.index.date) <= B)]
m = M.cpr(bn, "IN")
m = m[pd.to_datetime(m.entry_time).dt.date >= A].assign(g=lambda d: d.gross)
r = engines.bnf(start=A, end=B).assign(g=lambda d: d.gross)
compare("CPR on BANKNIFTY", m, r)

# --- SENSEX cluster
sx = index_bars("SENSEX_BSE_INDEX")
sx = sx[(pd.Index(sx.index.date) >= pd.Timestamp("2023-12-01").date()) & (pd.Index(sx.index.date) <= B)]
_orig_load = ra.load


def _load(path, name):
    mod = _orig_load(path, name)
    if "sensex_cluster" in str(path):
        mod.active_day = lambda *_a, **_k: (True, "")
        mod.MAX_PRIOR_MOVE_PCT = None
    return mod


ra.load = _load
LB.FIRST, LB.LAST = A, B
LB.sensex_bars = lambda client=None: sx[["open", "high", "low", "close"]]
r = LB.sensex_bt()
r = r.assign(g=r.net + r.lots * 10.0)  # live_vs_bt books live.COST_PTS (10) a lot
m = M.sensex(sx, "IN")
ra.load = _orig_load
m = m[pd.to_datetime(m.entry_time).dt.date >= A].assign(g=lambda d: d.gross)
compare("SENSEX cluster on SENSEX (moved rule off)", m, r)

# --- NIFTY 2-candle
fr0, _ = engines._nf_base()
nf = fr0[["open", "high", "low", "close", "volume"]].copy()
nf["seg"], nf["fac"] = 0, 1.0
nf["k"] = 1.0
keep = fr0.index
ref_fr = fr0.copy()
engines._NF.clear()
r = engines.nifty(cost=0.0, start=A, end=B, VIX_MIN=None).assign(g=lambda d: d.net)
m = M.nifty(nf, "IN")
m = m[(pd.to_datetime(m.entry_time).dt.date >= A) & (pd.to_datetime(m.entry_time).dt.date <= B)]
lots = 1
m = m.assign(g=m.gross)
compare("NIFTY 2-candle on NIFTY", m, r)

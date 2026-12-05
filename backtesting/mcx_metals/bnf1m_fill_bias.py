"""Size of the stop-fill bias in the BANKNIFTY 1m cluster backtest (paper strategy).

The research harness and the script replay fill a stop at its level even when the stop was
just moved (TIGHTEN to -1R, LOCK to +0.25R) to a level the price had already passed, so the
next bar opens through it. Live, the script exits at market there. This compares the live
paper rules (VIX > 13, 0.6% moved rule, entries 09:30..12:30) with both fills, cost 10 pts.

Run: uv run python backtesting/mcx_metals/bnf1m_fill_bias.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metals_strats as M  # noqa: E402

sys.path.insert(0, str(M.ROOT / "backtesting/bnf_cluster_1m"))
import research as R  # noqa: E402

b1 = R.load_1m()
b1["volume"], b1["seg"], b1["fac"] = 0.0, 0, 1.0
b1["k"] = 1.0
v = pd.read_parquet(R.VIX).sort_index()
v = v[~v.index.duplicated(keep="last")].close
v.index = v.index + pd.Timedelta(minutes=5)  # a 5m VIX bar is known at its end
lot = 30
for fill in ("level", "open"):
    t = M.bnf1m(b1, "IN", vix=v, fill=fill)
    t["g"] = t["gross"]
    t["net10"] = t["g"] - 10.0
    ts = pd.to_datetime(t.entry_time)
    for lab, msk in (("all", ts.notna()), ("last 2y", ts >= ts.max() - pd.Timedelta(days=730)),
                     ("last 1y", ts >= ts.max() - pd.Timedelta(days=365))):
        x = t[msk]
        print(f"fill at {fill:5s} {lab:8s} trades {len(x):4d} win {100 * (x.net10 > 0).mean():5.1f}% "
              f"PF {M.pf(x.net10):.2f} net {x.net10.sum():+8.1f} pts = Rs {x.net10.sum() * lot:+,.0f}")

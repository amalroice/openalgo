"""Save full-history trade lists (all columns) of the NIFTY-linked strategies for the VIX-range study."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
BT = HERE.parent
for p in ("robustness", "futures_underlying", "new_indices"):
    sys.path.insert(0, str(BT / p))
sys.argv = sys.argv[:1]
import compare as C  # noqa: E402
import engines as E  # noqa: E402

vix = C.vix_series()
nf = E.nifty(start=date(2016, 1, 1))
nf.to_pickle(HERE / "out" / "t_nifty2c.pkl")
print("nifty", nf.columns.tolist(), len(nf), flush=True)
m = E.bnf_module()
bn = E.bnf(start=date(2016, 1, 1))
bn = bn[(bn.vix >= m.VIX_MIN) & (bn.vix <= m.VIX_MAX)]
bn.to_pickle(HERE / "out" / "t_bnfcpr.pkl")
print("bnf", bn.columns.tolist(), len(bn), flush=True)
C.FIRST = date(2016, 1, 1)
sx = C.run_sensex(C.spot_bars("SENSEX"), vix)
sx.to_pickle(HERE / "out" / "t_sensex.pkl")
print("sensex", sx.columns.tolist(), len(sx), flush=True)
td = C.run_trend(C.spot_bars("NIFTY"), vix)
td.to_pickle(HERE / "out" / "t_trend.pkl")
print("trend", td.columns.tolist(), len(td), flush=True)

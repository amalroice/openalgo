"""NIFTY trend-day, spot signal vs futures signal, 2016-2026 (the one 2-year candidate from compare.py).

Option leg: 100-pt ITM, Black-Scholes at India VIX (monthly expiry before 2019-02-11, weekly
after), same costs as compare.py. Futures: data/NIFTY_FUT_5m_long.parquet, roll-adjusted.
Plain book and QUALITY book (VIX >= 12 and ATR14/ATR60 >= 0.9, ATRs from the signal source).

Run: uv run python backtesting/futures_underlying/trend_long.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402

C.FIRST = pd.Timestamp("2016-07-15").date()


def atr_rel(bars: pd.DataFrame) -> pd.Series:
    b = bars[(bars.index.hour * 60 + bars.index.minute >= 555) & (bars.index.hour * 60 + bars.index.minute < 915)]
    g = b.groupby(b.index.date)
    rng = g.high.max() - g.low.min()
    return (rng.rolling(14).mean() / rng.rolling(60).mean()).shift(1)


def main() -> None:
    vix = C.vix_series()
    sp = C.spot_bars("NIFTY")
    fu = C.fut_bars("NIFTY", sp, "_long")
    last = min(sp.index[-1], fu.index[-1]).date()
    sp, fu = sp[sp.index.date <= last], fu[fu.index.date <= last]
    basis = (fu["close"] - sp["close"].reindex(fu.index)).dropna()
    monthly = C.monthly_expiries("NIFTY", pd.DatetimeIndex(pd.to_datetime(sorted(set(fu.index.date)))))
    print(f"rolls adjusted {len(fu.attrs['rolls'])}, futures from {fu.index[0].date()}, to {last}")
    out = {}
    for src, bars, bs_ in (("spot", sp, None), ("fut", fu, basis)):
        t = C.run_trend(bars, vix)
        t = t[pd.to_datetime(t["date"]) >= pd.Timestamp(fu.index[0].date()) + pd.Timedelta(days=45)]
        t = C.value(t, "NIFTY", 100, bs_, monthly)
        t["atr_rel"] = atr_rel(bars).reindex(pd.to_datetime(t["date"]).dt.date).to_numpy()
        out[src] = t
    a, b = out["spot"], out["fut"]
    pd.concat([a.assign(src="spot"), b.assign(src="fut")]).to_pickle(HERE / "trend_long_trades.pkl")
    rows = []
    for book in ("plain", "quality"):
        for y in list(range(2016, 2027)) + ["2016-23", "2024-26", "all"]:
            def sel(t, y=y, book=book):
                yr = pd.to_datetime(t["date"]).dt.year
                m = (yr == y) if isinstance(y, int) else (
                    (yr <= 2023) if y == "2016-23" else (yr >= 2024) if y == "2024-26" else yr > 0)
                if book == "quality":
                    m &= (t["vix"] >= 12) & (t["atr_rel"] >= 0.9)
                return t[m]
            aa, bb = sel(a), sel(b)

            def pf(x):
                w, lo = x[x > 0].sum(), -x[x < 0].sum()
                return round(w / lo, 2) if lo else np.inf
            rows.append({"book": book, "period": y, "spot_n": len(aa), "spot_opt_pf": pf(aa.opt_rs),
                         "spot_opt_k": round(aa.opt_rs.sum() / 1000, 1), "spot_pts_pf": pf(aa.pts_rs),
                         "fut_n": len(bb), "fut_opt_pf": pf(bb.opt_rs), "fut_opt_k": round(bb.opt_rs.sum() / 1000, 1),
                         "fut_pts_pf": pf(bb.pts_rs), "fut_trade_pf": pf(bb.fut_rs),
                         "fut_trade_k": round(bb.fut_rs.sum() / 1000, 1)})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

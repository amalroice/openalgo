"""All six host strategies combined, one calendar month (default January), 2016-2026 (backtest replays, Rs per lot).

Same valuation as combined_2026.py; the slow 1m BANKNIFTY replay runs only on January days.
Run: uv run python backtesting/robustness/january_combined.py [month number, default 1]
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd

MONTH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
sys.argv = sys.argv[:1]  # combined_2026 reads argv as dates on import

import combined_2026 as CB  # noqa: E402  (sets sys.path for the other engines)
from combined_2026 import C, E, MW, RS, VIX, load_1m, frame  # noqa: E402

YEARS = range(2016, 2027)


def main() -> None:
    vix = C.vix_series()
    parts = []
    nf = E.nifty(start=date(2016, 1, 1))
    parts.append(frame(nf, "date", nf["net"] * 65, "NIFTY 2-candle"))
    m = E.bnf_module()
    bn = E.bnf(start=date(2016, 1, 1))
    bn = bn[(bn.vix >= m.VIX_MIN) & (bn.vix <= m.VIX_MAX)]
    parts.append(frame(bn, "date", bn["net"] * 30, "BANKNIFTY CPR"))
    C.FIRST = date(2016, 1, 1)
    sx = C.run_sensex(C.spot_bars("SENSEX"), vix)
    parts.append(frame(sx, "date", sx["pts"] * 20, "SENSEX cluster"))
    td = C.run_trend(C.spot_bars("NIFTY"), vix)
    parts.append(frame(td, "date", td["pts"] * 65, "NIFTY trend-day"))
    for name in ("NIFTYNXT50", "MIDCPNIFTY"):
        t = MW.trades(name)
        parts.append(frame(t, "day", t["pts_rs"], "Afternoon momentum"))
    print("fast engines done", flush=True)
    b1 = load_1m()
    v1 = pd.read_parquet(VIX).sort_index()
    v1 = v1[~v1.index.duplicated(keep="last")].close
    v1.index = v1.index + pd.Timedelta(minutes=5)
    for y in YEARS:
        m0 = pd.Timestamp(y, MONTH, 1)
        m1 = m0 + pd.offsets.MonthBegin(1)
        tz = b1.index.tz
        win = b1[(b1.index >= (m0 - pd.Timedelta(days=60)).tz_localize(tz)) & (b1.index < m1.tz_localize(tz))]
        if len(win) == 0 or not (win.index.month == MONTH).any():
            continue
        c1 = RS.replay(win, v1, m0.date(), (m1 - pd.Timedelta(days=1)).date())
        if len(c1):
            parts.append(frame(c1, "entry_time", c1["net"] * 30, "BANKNIFTY 1m cluster"))
        print("1m month", MONTH, y, len(c1), flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df[df.date.dt.month == MONTH]
    df["year"] = df.date.dt.year
    df.to_pickle(CB.HERE / "out" / f"month{MONTH:02d}_combined.pkl")

    def stats(x):
        lo = -x[x < 0].sum()
        return pd.Series({"trades": len(x), "win%": round((x > 0).mean() * 100, 1),
                          "PF": round(x[x > 0].sum() / lo, 2) if lo else np.inf, "net_Rs": round(x.sum())})

    pd.set_option("display.width", 220)
    tab = df.groupby("year").rs.apply(stats).unstack()
    print(f"\nMONTH {MONTH}, all six combined, Rs per lot")
    print(tab.to_string())
    print(f"profitable years: {(tab.net_Rs > 0).sum()} of {len(tab)}")
    print("\nnet Rs by strategy and year")
    print(df.pivot_table(index="strategy", columns="year", values="rs", aggfunc="sum").round(0).fillna(0).to_string())


if __name__ == "__main__":
    main()

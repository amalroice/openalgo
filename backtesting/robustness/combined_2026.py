"""All six host strategies combined, month by month, on their current rules (backtest replays).

Each trade is valued in index points after the strategy's usual point cost x its lot size (Rs per
lot, before option effects), so every book counts in the same currency:
  NIFTY 2-candle         engines.nifty() on the live script (1 lot), lot 65
  BANKNIFTY CPR          engines.bnf() on the live script + its VIX 12-25 entry band, lot 30
  SENSEX cluster         futures_underlying/compare.run_sensex (live rules + 0.6% rule), lot 20
  BANKNIFTY 1m cluster   bnf_cluster_1m/replay_script.replay (the script's own functions), lot 30
  NIFTY trend-day        compare.run_trend (k0.7 s0.4 10:45-14:00, plain book, paper), lot 65
  Afternoon momentum     new_indices/monthwise (NIFTYNXT50 lot 25 + MIDCPNIFTY lot 120, paper)

Run: uv run python backtesting/robustness/combined_2026.py [start] [end]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parent
for p in ("robustness", "futures_underlying", "bnf_cluster_1m", "new_indices"):
    sys.path.insert(0, str(BT / p))
import compare as C  # noqa: E402
import engines as E  # noqa: E402
import monthwise as MW  # noqa: E402
import replay_script as RS  # noqa: E402
from research import VIX, load_1m  # noqa: E402

START = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-01-01").date()
END = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-11-30").date()


def frame(df, date_col, rs, name):
    s = pd.to_datetime(df[date_col])
    if s.dt.tz is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = pd.DataFrame({"date": s.dt.normalize().to_numpy(), "rs": rs.to_numpy(float)})
    d["strategy"] = name
    return d


def main() -> None:
    vix = C.vix_series()
    parts = []
    nf = E.nifty(start=START)
    parts.append(frame(nf, "date", nf["net"] * 65, "NIFTY 2-candle"))
    m = E.bnf_module()
    bn = E.bnf(start=START)
    bn = bn[(bn.vix >= m.VIX_MIN) & (bn.vix <= m.VIX_MAX)]
    parts.append(frame(bn, "date", bn["net"] * 30, "BANKNIFTY CPR"))
    C.FIRST = START
    sx = C.run_sensex(C.spot_bars("SENSEX"), vix)
    parts.append(frame(sx, "date", sx["pts"] * 20, "SENSEX cluster"))
    b1 = load_1m()
    v1 = pd.read_parquet(VIX).sort_index()
    v1 = v1[~v1.index.duplicated(keep="last")].close
    v1.index = v1.index + pd.Timedelta(minutes=5)
    c1 = RS.replay(b1, v1, START, END)
    parts.append(frame(c1, "entry_time", c1["net"] * 30, "BANKNIFTY 1m cluster"))
    td = C.run_trend(C.spot_bars("NIFTY"), vix)
    parts.append(frame(td, "date", td["pts"] * 65, "NIFTY trend-day"))
    for name in ("NIFTYNXT50", "MIDCPNIFTY"):
        t = MW.trades(name)
        parts.append(frame(t, "day", t["pts_rs"], "Afternoon momentum"))
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.date.dt.date >= START) & (df.date.dt.date <= END)]
    df.to_pickle(HERE / "out" / "combined_2026.pkl")

    def stats(x):
        lo = -x[x < 0].sum()
        return pd.Series({"trades": len(x), "win%": round((x > 0).mean() * 100, 1),
                          "PF": round(x[x > 0].sum() / lo, 2) if lo else np.inf, "net_Rs": round(x.sum())})

    df["month"] = df.date.dt.strftime("%Y-%m")
    pd.set_option("display.width", 220)
    print(f"ALL SIX COMBINED, {START} .. {END}, Rs per lot (index points x lot, after point costs)")
    tab = df.groupby("month").rs.apply(stats).unstack()
    tab.loc["TOTAL"] = stats(df.rs)
    print(tab.to_string())
    print("\nPF by strategy and month (trades in brackets)")
    cell = df.groupby(["strategy", "month"]).rs.agg(
        lambda x: f"{(x[x > 0].sum() / -x[x < 0].sum()) if (x < 0).any() else float('inf'):.2f} ({len(x)})")
    print(cell.unstack().fillna("-").to_string())
    print("\ntotal by strategy")
    print(df.groupby("strategy").rs.apply(stats).unstack().to_string())


if __name__ == "__main__":
    main()

"""NIFTY trend-day (k0.7 s0.4 no target 10:45-14:00): VIX and ATR quality filters (2026-12-06).

Each trade is tagged at the signal bar (no lookahead):
  vix      India VIX close of the signal 5m bar (bad <5 prints replaced as in vix_ranges.py)
  atr_pct  14-day mean daily range as % of the entry price
  atr_rel  14-day ATR / 60-day ATR (is the market wider than usual)
Bands are reported per period; filters are picked on 2016-2023 only and then checked on
2024-2026 and 2026. Points per trade after 3 pts cost, Rs per 65-qty lot.

Run: uv run python backtesting/index_intraday/trend_day_filters.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "backtesting/vix_ranges"))
import index_ideas as X  # noqa: E402
import trend_day as T  # noqa: E402
from vix_ranges import VIX  # noqa: E402

LOT = 65


def trades() -> pd.DataFrame:
    D = X.load("NIFTY")
    e, side = T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], 0.7, 645, 840)
    days = np.flatnonzero(e >= 0)
    ei = e[days]
    dates, side, p = T.run(D, 0.7, 0.4, "none", 645, 840)
    entry = D["o"][ei]
    sig_ts = pd.to_datetime(D["dates"][days]) + pd.to_timedelta(D["mod"][ei - 1], unit="m")
    v = VIX.sort_index()
    if v.index.tz is not None:
        v.index = v.index.tz_localize(None)
    pos = v.index.searchsorted(sig_ts, side="right") - 1
    vix = np.where(pos >= 0, v.to_numpy()[np.clip(pos, 0, None)], np.nan)
    stale = (sig_ts - v.index[np.clip(pos, 0, None)]) > pd.Timedelta(hours=18)
    vix[stale] = np.nan
    dh, dl = np.maximum.reduceat(D["h"], D["ds"]), np.minimum.reduceat(D["lo"], D["ds"])
    atr60 = pd.Series(dh - dl).rolling(60).mean().shift(1).to_numpy()
    return pd.DataFrame({"date": pd.to_datetime(dates), "side": side, "pts": p * entry / 100,
                         "vix": vix, "atr_pct": D["atr"][days] / entry * 100,
                         "atr_rel": D["atr"][days] / atr60[days]})


def st(q: pd.DataFrame) -> dict:
    w, l = q.pts[q.pts > 0].sum(), -q.pts[q.pts < 0].sum()
    eq = np.r_[0, q.pts.cumsum().to_numpy()]
    return {"n": len(q), "win": round((q.pts > 0).mean() * 100, 1) if len(q) else np.nan,
            "pf": round(w / l, 2) if l else np.inf, "pts": round(q.pts.sum()),
            "rs": round(q.pts.sum() * LOT), "dd": round((np.maximum.accumulate(eq) - eq).max())}


PERIODS = {"train16-23": ("2016", "2023"), "test24-26": ("2024", "2026"), "y2026": ("2026", "2026"),
           "all": ("2016", "2026")}


def per(df: pd.DataFrame, mask: pd.Series) -> dict:
    out = {}
    for k, (a, b) in PERIODS.items():
        y = df.date.dt.year
        q = df[mask & (y >= int(a)) & (y <= int(b))]
        s = st(q)
        out[k] = f"{s['n']:>3} w{s['win']:>5} pf{s['pf']:>5} {s['pts']:>6}p"
    return out


def main() -> None:
    df = trades()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    true = pd.Series(True, index=df.index)
    print("tagged", df.vix.notna().mean().round(3), "with VIX")
    for col, edges in (("vix", [0, 11, 12, 13, 14, 15, 17, 20, 99]),
                       ("atr_pct", [0, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 9]),
                       ("atr_rel", [0, 0.8, 0.9, 1.0, 1.1, 1.25, 9])):
        rows = {}
        b = pd.cut(df[col], edges)
        for lab in b.cat.categories:
            rows[str(lab)] = per(df, b == lab)
        print(f"\n=== bands of {col}")
        print(pd.DataFrame(rows).T.to_string())
    filters = {
        "base": true,
        "vix>=12": df.vix >= 12, "vix>=13": df.vix >= 13, "vix>=14": df.vix >= 14,
        "vix<=20": df.vix <= 20, "vix 12-20": df.vix.between(12, 20),
        "atr%>=0.9": df.atr_pct >= 0.9, "atr%>=1.0": df.atr_pct >= 1.0,
        "atr_rel>=0.9": df.atr_rel >= 0.9, "atr_rel>=1.0": df.atr_rel >= 1.0,
        "atr_rel<=1.25": df.atr_rel <= 1.25,
        "vix>=12 & atr_rel>=0.9": (df.vix >= 12) & (df.atr_rel >= 0.9),
        "vix>=13 & atr%>=0.9": (df.vix >= 13) & (df.atr_pct >= 0.9),
        "shorts only": df.side < 0, "shorts | vix>=14": (df.side < 0) | (df.vix >= 14),
    }
    print("\n=== filters (n, win%, PF, NIFTY pts)")
    print(pd.DataFrame({k: per(df, m) for k, m in filters.items()}).T.to_string())
    print("\n=== 2026 detail")
    y = df[df.date.dt.year == 2026]
    print(pd.DataFrame({k: st(y[m[y.index]]) for k, m in filters.items()}).T.to_string())
    df.to_pickle(HERE / "out" / "trend_day_tagged.pkl")


if __name__ == "__main__":
    main()

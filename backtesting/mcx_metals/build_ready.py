"""Build clean, analysis-ready MCX commodity files from the raw Angel downloads.

Input  workspace/indicators/data/mcx/<NAME>_1m.parquet and <NAME>_5m.parquet (fetch_mcx.py).
Output workspace/indicators/data/mcx/ready/<NAME>_{1m,5m,15m,60m,D}.parquet and coverage.csv.

What it does:
- 5m: the raw 5m file, plus any day it lacks that the 1m file has (resampled). Older 5m
  downloads were cut by Angel's 8000-bar request cap, so the 1m file covers more days.
- Day flags, from 5m: `keep` is False on thin days (volume < 20% of the median of the 20
  previous days, or fewer than 60 bars). These are the expiring contract's last days, which
  Angel's stitched series keeps before jumping to the next month. `seg` numbers runs of
  kept days; a new segment starts after a dropped day or a gap of more than 4 calendar
  days. Do not carry SMA/ATR/previous-day levels across a segment change (price jumps
  at the roll). Same rules as metals_strats.day_table.
- Every output carries columns open high low close volume keep seg, IST index, weekdays
  only. Rows with keep False are kept so the caller decides; filter with df[df.keep].

Run:  uv run python backtesting/mcx_metals/build_ready.py GOLD SILVER CRUDEOIL NATURALGAS
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "workspace/indicators/data/mcx"
OUT = DATA / "ready"
IST = "Asia/Kolkata"
COLS = ["open", "high", "low", "close", "volume"]
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def read(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    d = pd.read_parquet(path).sort_index()
    d = d[~d.index.duplicated(keep="last")]
    d.index = pd.to_datetime(d.index)
    if d.index.tz is None:
        d.index = d.index.tz_localize(IST)
    d.index = d.index.tz_convert(IST)
    d = d[d.index.dayofweek < 5][COLS].astype(float)
    return d[(d["high"] >= d["low"]) & (d["close"] > 0)]


def resample(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    # bins anchored at midnight IST, so 15m/60m bars start at 09:00, 09:15 / 09:00, 10:00
    r = d.resample(rule, label="left", closed="left").agg(AGG)
    return r.dropna(subset=["close"])


def day_flags(d5: pd.DataFrame) -> pd.DataFrame:
    g = d5.groupby(d5.index.date).agg(vol=("volume", "sum"), n=("close", "size"))
    g.index = pd.to_datetime(g.index)
    med = g["vol"].rolling(20, min_periods=5).median().shift(1)
    g["keep"] = ~(g["vol"] < 0.2 * med) & (g["n"] >= 60)
    seg, cur, last_kept, dropped = [], 0, None, False
    for day, keep in g["keep"].items():
        if not keep:
            dropped = True
            seg.append(-1)
            continue
        if last_kept is not None and (dropped or (day - last_kept).days > 4):
            cur += 1
        seg.append(cur)
        last_kept, dropped = day, False
    g["seg"] = seg
    return g


def tag(d: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    day = pd.to_datetime(pd.Index(d.index.date))
    d = d.copy()
    d["keep"] = g["keep"].reindex(day).fillna(False).to_numpy(bool)
    d["seg"] = g["seg"].reindex(day).fillna(-1).to_numpy(int)
    return d


def build(name: str) -> dict:
    d1 = read(DATA / f"{name}_1m.parquet")
    d5 = read(DATA / f"{name}_5m.parquet")
    if d1 is None and d5 is None:
        raise SystemExit(f"{name}: no raw files")
    added = 0
    if d1 is not None:
        r5 = resample(d1, "5min")
        have = set(d5.index.date) if d5 is not None else set()
        extra = r5[[x not in have for x in r5.index.date]]
        added = len(set(extra.index.date))
        d5 = pd.concat([d5, extra]).sort_index() if d5 is not None else r5
        # sanity: on days both have, resampled 1m closes should match the raw 5m closes
        both = d5.index.intersection(r5.index)
        both = both[[x in have for x in both.date]]
        if len(both):
            diff = (d5.loc[both, "close"] - r5.loc[both, "close"]).abs() / d5.loc[both, "close"]
            match = float((diff < 1e-4).mean())
        else:
            match = float("nan")
    else:
        match = float("nan")
    g = day_flags(d5)
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {"5m": d5, "15m": resample(d5, "15min"), "60m": resample(d5, "60min")}
    if d1 is not None:
        frames["1m"] = d1
    daily = d5.groupby(d5.index.date).agg(AGG)
    daily.index = pd.to_datetime(daily.index).tz_localize(IST)
    frames["D"] = daily
    for iv, f in frames.items():
        tag(f, g).to_parquet(OUT / f"{name}_{iv}.parquet")
    days = pd.Series(sorted(g.index))
    last5 = g[g.index >= g.index[-1] - pd.DateOffset(years=5)]
    holes = days.diff().dt.days
    big = [(days[k - 1].date(), days[k].date(), int(holes[k])) for k in range(1, len(days)) if holes[k] > 7]
    return {
        "name": name, "first": g.index[0].date(), "last": g.index[-1].date(),
        "days": len(g), "kept_days": int(g["keep"].sum()), "segments": int(g["seg"].max() + 1),
        "days_from_1m": added, "close_match_1m_vs_5m": round(match, 4),
        "last5y_days": len(last5), "last5y_kept": int(last5["keep"].sum()),
        "holes_over_7d": len(big), "biggest_hole": max(big, key=lambda x: x[2]) if big else "",
        "bars_1m": len(d1) if d1 is not None else 0, "bars_5m": len(d5),
    }


def main() -> None:
    rows = [build(n) for n in sys.argv[1:]]
    rep = pd.DataFrame(rows)
    path = OUT / "coverage.csv"
    if path.is_file():
        old = pd.read_csv(path)
        rep = pd.concat([old[~old["name"].isin(rep["name"])], rep])
    rep.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        sys.stdout.write(rep.to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

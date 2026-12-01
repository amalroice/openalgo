"""Append one day of 5m bars to workspace/indicators/data/long2016 for NIFTY, BANKNIFTY,
INDIAVIX and the NIFTY 50 constituents. Each changed file is backed up once as
<name>.bak<YYYYMMDD> before writing.

A day fetched on its own evening still holds Angel's closing-auction prints (a 15:20 bar
Angel later removes, an odd 15:25 bar, sometimes a partial 15:00/15:05 bar), so it is noted
in out/provisional_days.json and refresh() replaces it on a later day.

Run:  uv run python backtesting/robustness/fetch_day.py 2026-11-13
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "workspace" / "indicators" / "backtests"))

import nifty_percent_trail_replay as hz  # noqa: E402
from openalgo import api  # noqa: E402

from database.auth_db import get_api_key_for_tradingview  # noqa: E402

DATA = REPO / "workspace/indicators/data/long2016"
PENDING = Path(__file__).resolve().parent / "out" / "provisional_days.json"
OHLC = ["open", "high", "low", "close"]
_CLIENT = []


# Seconds between symbols. ~55 symbols a day at 0.3 s (plus the server's own
# 0.5 s pacing) tripped Angel's history limit; 1 s keeps a day well under it.
PACE = 1.0


def _client():
    if not _CLIENT:
        _CLIENT.append(
            api(api_key=get_api_key_for_tradingview("Amal Roice"), host="http://127.0.0.1:5000")
        )
    return _CLIENT[0]


def hist(sym: str, ex: str, DAY: str) -> pd.DataFrame:
    for attempt in range(1, 4):
        try:
            res = _client().history(
                symbol=sym, exchange=ex, interval="5m", start_date=DAY, end_date=DAY
            )
            if hasattr(res, "empty"):
                return res
            print(f"  {sym}: {str(res)[:120]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {sym} raised {exc!r}", flush=True)
        # Angel's history cap is also per minute: a short wait just hits it again.
        time.sleep(5.0 * attempt)
    return pd.DataFrame()


def append(path: Path, new: pd.DataFrame, DAY: str) -> int:
    if new.empty:
        return 0
    old = pd.read_parquet(path)
    new = new.copy()
    new.index = pd.to_datetime(new.index)
    if new.index.tz is None:
        new.index = new.index.tz_localize("Asia/Kolkata")
    new.index = new.index.tz_convert(old.index.tz)
    new.index.name = old.index.name
    for c in old.columns:
        if c not in new:
            new[c] = 0
    new = new[old.columns].astype(old.dtypes.to_dict())
    bak = path.with_name(path.name + f".bak{DAY.replace('-', '')}")
    if not bak.exists():
        shutil.copy2(path, bak)
    both = pd.concat([old, new]).sort_index()
    both = both[~both.index.duplicated(keep="last")]
    both.to_parquet(path)
    return len(both) - len(old)


def fetch(DAY: str, quiet: bool = False) -> int:
    """Append DAY's 5m bars to every file. Returns how many files gained bars."""
    if DAY == str(date.today()):
        _save_pending(pending() | {DAY})
    changed = 0
    for sym, ex, stem in _jobs():
        path = DATA / f"{stem}.parquet"
        if not path.is_file():
            print(f"  no file {path.name}, skipped", flush=True)
            continue
        n = append(path, hist(sym, ex, DAY), DAY)
        changed += n > 0
        if not quiet:
            print(f"{stem}: +{n} bars", flush=True)
        time.sleep(PACE)
    return changed


def _jobs() -> list[tuple[str, str, str]]:
    jobs = [
        ("NIFTY", "NSE_INDEX", "NIFTY_NSE_INDEX"),
        ("BANKNIFTY", "NSE_INDEX", "BANKNIFTY_NSE_INDEX"),
        ("INDIAVIX", "NSE_INDEX", "INDIAVIX_NSE_INDEX"),
    ]
    jobs += [(s, "NSE", f"{hz.FILE_FIXUP.get(s, s)}_NSE") for s in hz.CONSTITUENTS]
    return jobs


def pending() -> set[str]:
    """Days fetched on their own evening and not yet replaced by Angel's final bars."""
    return set(json.loads(PENDING.read_text(encoding="utf-8"))) if PENDING.exists() else set()


def _save_pending(days: set[str]) -> None:
    PENDING.parent.mkdir(exist_ok=True)
    PENDING.write_text(json.dumps(sorted(days)), encoding="utf-8")


def _ist(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("Asia/Kolkata")
    df.index = df.index.tz_convert("Asia/Kolkata")
    return df


def replace_day(path: Path, new: pd.DataFrame, DAY: str) -> str:
    """Replace DAY in one file. Returns changed / same / empty / provisional / short / mismatch.

    Nothing is written unless the refetch is complete, has no auction bar (15:20 without
    15:15) and agrees with the cached OHLC of every bar before 15:00. Only <name>.bak-refresh
    (the file before its last refresh) is kept.
    """
    if new.empty:
        return "empty"
    new = _ist(new)
    new = new[new.index.strftime("%Y-%m-%d") == DAY]
    old = pd.read_parquet(path)
    ist = old.index.tz_convert("Asia/Kolkata")
    k = ist.strftime("%Y-%m-%d") == DAY
    cur = old[k].copy()
    cur.index = ist[k]
    if new.empty or cur.empty:
        return "empty"
    hm = set(new.index.strftime("%H:%M"))
    if "15:20" in hm and "15:15" not in hm:
        return "provisional"
    if "15:25" not in hm or len(new) < len(cur) - 2:
        return "short"
    a, b = (x[x.index.strftime("%H:%M") < "15:00"][OHLC].astype(float) for x in (cur, new))
    if not a.index.equals(b.index) or ((a - b).abs() > 0.011).any().any():
        return "mismatch"
    for c in old.columns:
        if c not in new:
            new[c] = 0
    new = new[old.columns].astype(old.dtypes.to_dict())
    new.index = new.index.tz_convert(old.index.tz)
    new.index.name = old.index.name
    if new.equals(old[k]):
        return "same"
    both = pd.concat([old[~k], new]).sort_index()
    tmp = path.with_name(path.name + ".tmprefresh")
    both.to_parquet(tmp)
    shutil.copy2(path, path.with_name(path.name + ".bak-refresh"))
    os.replace(tmp, path)
    return "changed"


def refresh(DAY: str) -> dict[str, list[str]]:
    """Replace DAY in every file with Angel's final bars. The day stays pending, to be tried
    again, if any fetch failed or Angel still serves the auction bars."""
    done: dict[str, list[str]] = {}
    for sym, ex, stem in _jobs():
        path = DATA / f"{stem}.parquet"
        if path.is_file():
            done.setdefault(replace_day(path, hist(sym, ex, DAY), DAY), []).append(stem)
            time.sleep(PACE)
    if not {"empty", "provisional", "short"} & set(done):
        _save_pending(pending() - {DAY})
    return done


def refresh_pending() -> None:
    """Refresh every pending day that is already over. Called by live_journal.py."""
    for day in sorted(d for d in pending() if d < str(date.today())):
        print(f"  refreshing {day} with Angel's final bars ...", flush=True)
        done = refresh(day)
        print("   ", ", ".join(f"{k} {len(v)}" for k, v in sorted(done.items())), flush=True)
        for k in ("mismatch", "empty", "provisional", "short"):
            if k in done:
                print(f"    {k}, left as they were: {', '.join(done[k][:8])}", flush=True)
        if day in pending():
            print(f"    {day} is not final yet; will try again on the next run", flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1])

"""Fill the days missing from <NAME>_1m.parquet (present in <NAME>_5m.parquet) in small chunks.

Angel truncates long 1m requests on MCX (~870 bars a session), so fetch_mcx.py's 25-day
chunks left 5-10 days a month empty. This re-requests each run of missing days, at most
4 calendar days a call, and merges the result into the 1m file (backup kept once).

Run:  uv run python backtesting/mcx_metals/fill_1m.py GOLD=GOLD04DEC26FUT SILVER=SILVER04DEC26FUT
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from openalgo import api  # noqa: E402

from database.auth_db import get_api_key_for_tradingview  # noqa: E402

DATA = REPO / "workspace/indicators/data/mcx"
IST = "Asia/Kolkata"


def days_of(path: Path) -> set:
    d = pd.read_parquet(path)
    idx = pd.to_datetime(d.index).tz_convert(IST)
    return set(idx[idx.dayofweek < 5].date)


def runs(days: list) -> list[tuple]:
    out, s, e = [], None, None
    for d in sorted(days):
        if s is None:
            s = e = d
        elif (d - e).days <= 3 and (d - s).days < 4:
            e = d
        else:
            out.append((s, e))
            s = e = d
    if s is not None:
        out.append((s, e))
    return out


def main() -> None:
    c = api(api_key=get_api_key_for_tradingview("Amal Roice"), host="http://127.0.0.1:5000")
    for name, sym in (a.split("=") for a in sys.argv[1:]):
        p1 = DATA / f"{name}_1m.parquet"
        missing = sorted(days_of(DATA / f"{name}_5m.parquet") - days_of(p1))
        rr = runs(missing)
        sys.stdout.write(f"{name}: {len(missing)} days missing in {len(rr)} runs\n")
        sys.stdout.flush()
        parts = []
        for s, e in rr:
            for attempt in range(1, 4):
                res = c.history(symbol=sym, exchange="MCX", interval="1m",
                                start_date=str(s), end_date=str(e))
                if hasattr(res, "empty"):
                    if not res.empty:
                        parts.append(res)
                    break
                if isinstance(res, dict) and res.get("error_type") == "no_data":
                    break
                sys.stderr.write(f"{name} {s} retry {attempt}: {str(res)[:120]}\n")
                time.sleep(5 * attempt)
            time.sleep(1.0)
        if not parts:
            continue
        old = pd.read_parquet(p1)
        bak = p1.with_suffix(".parquet.bak-before-fill")
        if not bak.exists():
            shutil.copy2(p1, bak)
        new = pd.concat([old, *parts]).sort_index()
        new = new[~new.index.duplicated(keep="last")]
        new.to_parquet(p1)
        still = len(days_of(DATA / f"{name}_5m.parquet") - days_of(p1))
        sys.stdout.write(f"{name}: {len(old)} -> {len(new)} bars, still missing {still} days\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

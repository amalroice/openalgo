"""Fetch 5m bars of the NIFTY / BANKNIFTY / SENSEX current-month futures through the local OpenAlgo
server. Angel serves the live near contract's token with a continuous front-month history
(basis decays to ~0 at each monthly expiry and resets), which is what we stitch here.

Run: uv run python backtesting/futures_underlying/fetch_futures.py [start YYYY-MM-DD] [NAME,NAME] [suffix]
Output: data/<NAME>_FUT_5m<suffix>.parquet (raw, not roll-adjusted)
"""

from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openalgo import api

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[1] / ".env")
CONTRACTS = {"NIFTY": ("NIFTY29DEC26FUT", "NFO"), "BANKNIFTY": ("BANKNIFTY29DEC26FUT", "NFO"),
             "SENSEX": ("SENSEX31DEC26FUT", "BFO")}


def main() -> None:
    start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2024, 11, 1)
    client = api(api_key=os.environ["OPENALGO_API_KEY"], host="http://127.0.0.1:5000")
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONTRACTS)
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    for name in names:
        sym, ex = CONTRACTS[name]
        parts, a = [], start
        while a <= date.today():
            b = min(a + timedelta(days=29), date.today())
            r = None
            for attempt in range(4):
                r = client.history(symbol=sym, exchange=ex, interval="5m", start_date=str(a), end_date=str(b))
                if isinstance(r, pd.DataFrame):
                    break
                time.sleep(2 ** attempt)
            n = len(r) if isinstance(r, pd.DataFrame) else 0
            if n:
                parts.append(r)
            elif a.weekday() < 5:
                sys.stdout.write(f"  {name} {a}..{b}: EMPTY {r if not isinstance(r, pd.DataFrame) else ''}\n")
            a = b + timedelta(days=1)
            time.sleep(0.6)
        df = pd.concat(parts)
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_parquet(HERE / "data" / f"{name}_FUT_5m{suffix}.parquet")
        sys.stdout.write(f"{name}: {len(df)} bars {df.index[0]} .. {df.index[-1]}, "
                         f"{df.index.normalize().nunique()} days\n")


if __name__ == "__main__":
    main()

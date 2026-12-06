"""Fetch 5m spot history of NIFTYNXT50, FINNIFTY and MIDCPNIFTY (NSE_INDEX) via the local OpenAlgo server.

Run: uv run python backtesting/new_indices/fetch_indices.py [start YYYY-MM-DD]
Output: data/<NAME>_5m.parquet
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
NAMES = ("NIFTYNXT50", "FINNIFTY", "MIDCPNIFTY")


def main() -> None:
    start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2016, 1, 1)
    client = api(api_key=os.environ["OPENALGO_API_KEY"], host="http://127.0.0.1:5000")
    for name in NAMES:
        parts, a, empty = [], start, 0
        while a <= date.today():
            b = min(a + timedelta(days=29), date.today())
            r = None
            for attempt in range(4):
                r = client.history(symbol=name, exchange="NSE_INDEX", interval="5m", start_date=str(a),
                                   end_date=str(b))
                if isinstance(r, pd.DataFrame) and not r.empty:
                    break
                time.sleep(1.5 * 2 ** attempt)
            if isinstance(r, pd.DataFrame) and not r.empty:
                parts.append(r)
            else:
                empty += 1
            a = b + timedelta(days=1)
            time.sleep(0.6)
        df = pd.concat(parts)
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_parquet(HERE / "data" / f"{name}_5m.parquet")
        sys.stdout.write(f"{name}: {len(df)} bars {df.index[0]} .. {df.index[-1]}, "
                         f"{df.index.normalize().nunique()} days, {empty} empty 30-day chunks\n")


if __name__ == "__main__":
    main()

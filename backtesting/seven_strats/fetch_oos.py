"""Fetch history the seven strategies never saw during development, via the local OpenAlgo server.

  BANKNIFTY 1m 2017-01-01..2020-09-30 (the 1m cluster was built on 2020-10..2026-11)
  NIFTY 5m     2015-01-01..2015-12-31 (trend-day was built on 2016-01..2026-12)

Run: uv run python backtesting/seven_strats/fetch_oos.py
Output: data/BANKNIFTY_1m_2017_2020.parquet, data/NIFTY_5m_2015.parquet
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
JOBS = [("NIFTY", "5m", date(2015, 1, 1), date(2015, 12, 31), "NIFTY_5m_2015", 29),
        ("BANKNIFTY", "1m", date(2017, 1, 1), date(2020, 9, 30), "BANKNIFTY_1m_2017_2020", 20)]


def main() -> None:
    client = api(api_key=os.environ["OPENALGO_API_KEY"], host="http://127.0.0.1:5000")
    for sym, iv, start, stop, out, span in JOBS:
        parts, a, empty = [], start, []
        while a <= stop:
            b = min(a + timedelta(days=span), stop)
            r = None
            for attempt in range(5):
                r = client.history(symbol=sym, exchange="NSE_INDEX", interval=iv, start_date=str(a),
                                   end_date=str(b))
                if isinstance(r, pd.DataFrame) and not r.empty:
                    break
                time.sleep(2 * 2 ** attempt)
            if isinstance(r, pd.DataFrame) and not r.empty:
                parts.append(r)
            else:
                empty.append(str(a))
            a = b + timedelta(days=1)
            time.sleep(0.8)
        df = pd.concat(parts)
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_parquet(HERE / "data" / f"{out}.parquet")
        sys.stdout.write(f"{out}: {len(df)} bars {df.index[0]} .. {df.index[-1]}, "
                         f"{df.index.normalize().nunique()} days, empty chunks {empty}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

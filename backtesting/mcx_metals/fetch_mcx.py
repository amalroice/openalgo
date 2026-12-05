"""Fetch MCX gold and silver history from the broker (Angel) through the local OpenAlgo API.

Angel serves a stitched continuous history for the NEAREST contract of each MCX series
(e.g. GOLD04DEC26FUT returns bars from 2016), but not for later contracts. So fetch on or
before the near contract's expiry day, while it is still in the master.

Saves workspace/indicators/data/mcx/<NAME>_<interval>.parquet (IST index).

Run:  uv run python backtesting/mcx_metals/fetch_mcx.py 5m GOLD=GOLD04DEC26FUT SILVER=SILVER04DEC26FUT
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from openalgo import api  # noqa: E402

from database.auth_db import get_api_key_for_tradingview  # noqa: E402

OUT = REPO / "workspace/indicators/data/mcx"
# Angel returns at most 8000 bars a request and drops the EARLIEST bars past that.
# MCX energy trades ~870 1m bars a day, so keep each request well under the cap.
CHUNK_DAYS = {"1m": 8, "5m": 30, "15m": 90, "D": 1500}
BAR_CAP = 8000
START = pd.Timestamp("2016-01-01")


def main() -> None:
    interval = sys.argv[1]
    pairs = [a.split("=") for a in sys.argv[2:]]
    c = api(api_key=get_api_key_for_tradingview("Amal Roice"), host="http://127.0.0.1:5000")
    OUT.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp.today().normalize()
    step = pd.Timedelta(days=CHUNK_DAYS[interval])
    for name, sym in pairs:
        parts, s = [], START
        while s <= end:
            e = min(s + step - pd.Timedelta(days=1), end)
            for attempt in range(1, 4):
                res = c.history(symbol=sym, exchange="MCX", interval=interval,
                                start_date=s.strftime("%Y-%m-%d"), end_date=e.strftime("%Y-%m-%d"))
                if hasattr(res, "empty"):
                    if not res.empty:
                        parts.append(res)
                        if len(res) >= BAR_CAP:
                            sys.stderr.write(f"{name} {s.date()}: hit {BAR_CAP}-bar cap, start truncated\n")
                    break
                if isinstance(res, dict) and res.get("error_type") == "no_data":
                    break
                sys.stderr.write(f"{name} {s.date()} retry {attempt}: {str(res)[:120]}\n")
                time.sleep(5 * attempt)
            time.sleep(0.4)
            s = e + pd.Timedelta(days=1)
        if not parts:
            sys.stderr.write(f"{name}: no data\n")
            continue
        df = pd.concat(parts).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df.attrs["symbol"] = sym
        path = OUT / f"{name}_{interval}.parquet"
        df.to_parquet(path)
        sys.stdout.write(f"{name} {sym} {interval}: {len(df)} bars {df.index[0]} .. {df.index[-1]} -> {path.name}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

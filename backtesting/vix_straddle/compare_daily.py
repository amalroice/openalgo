"""Live straddle vs the logging-only strangles and 0.5 E cut rule, day by day, from the strategy's state files.

Rs are per the real book (fills for the straddle, bid/ask for the strangles; the cut copy enters at the straddle's fills), before charges.
Run after 15:15: uv run python backtesting/vix_straddle/compare_daily.py
"""

import json
from pathlib import Path

import pandas as pd

STATE = Path(__file__).resolve().parents[2] / "strategies" / "state"


def trades(name: str) -> list:
    path = STATE / name
    return json.loads(path.read_text()).get("closed", []) if path.exists() else []


def main() -> None:
    strangles = trades("vix_strangle_shadow.json")
    cuts = trades("vix_cut_shadow.json")
    if not strangles and not cuts:
        print("no strangle or cut trades logged yet")
        return
    first = min(t["opened"][:10] for t in strangles + cuts)
    rows = [("straddle", t) for t in trades("vix_straddle.json") if t["opened"][:10] >= first]
    rows += [(f"strangle {t['version']}", t) for t in strangles]
    rows += [("cut 0.5E", t) for t in cuts]
    t = pd.DataFrame([{"day": x["opened"][:10], "book": k, "ce": x["ce"], "ce_in": x["ce_in"], "ce_out": x["ce_out"],
                       "pe": x["pe"], "pe_in": x["pe_in"], "pe_out": x["pe_out"], "closed": x["closed"][11:16],
                       "why": x["why"].split(":")[0],
                       "cut": f"{x['cut_leg'].upper()} {x['cut_at'][11:16]}" if x.get("cut_leg") else "", "rs": round(x["rs"])} for k, x in rows])
    print(t.sort_values(["day", "book"]).to_string(index=False))
    by_day = t.pivot_table(index="day", columns="book", values="rs", aggfunc="sum")
    print("\nRs by day\n" + by_day.to_string(na_rep="-"))
    for k, r in t.groupby("book").rs:
        loss = -r[r < 0].sum()
        print(f"{k:14s} n {len(r):3d}  win {100 * (r > 0).mean():3.0f}%  PF "
              f"{r[r > 0].sum() / loss if loss else float('inf'):.2f}  net Rs {r.sum():+,.0f}")


if __name__ == "__main__":
    main()

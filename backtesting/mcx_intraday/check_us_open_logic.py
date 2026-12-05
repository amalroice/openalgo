"""Replay strategies/commodities/natgas_us_open_momentum.py's pure functions over the 5m backtest
data and compare with ideas.py config "ANCH US930 k0.8 with s0.3 none h120".

Run:  uv run python backtesting/mcx_intraday/check_us_open_logic.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ideas as I  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "us", HERE.parents[1] / "strategies" / "commodities" / "natgas_us_open_momentum.py")
US = importlib.util.module_from_spec(spec)
spec.loader.exec_module(US)

CFG = "ANCH US930 k0.8 with s0.3 none h120"


def main() -> None:
    D = I.load("NATURALGAS")
    cost = I.S.COST + I.slip_pct("NATURALGAS")
    ranges = np.maximum.reduceat(D["h"], D["ds"]) - np.minimum.reduceat(D["lo"], D["ds"])
    days, es, sides, sps, xs = [], [], [], [], []
    for k in range(D["n"]):
        dt = pd.Timestamp(D["dates"][k]).date()
        t = US.us_open_ist(dt)
        e = I.at(D, t.hour * 60 + t.minute)[k]
        atr = US.atr_from_ranges(list(ranges[max(0, k - US.ATR_DAYS):k]))
        if e <= D["ds"][k] or atr is None:
            continue
        side = US.signal_side(D["o"][D["ds"][k]], D["c"][e - 1], atr)
        if not side:
            continue
        xi = I.at(D, t.hour * 60 + t.minute + US.HOLD_MINUTES)[k]
        last = D["de"][k] - 1
        x = min(xi - 1 if xi > 0 else last, last)
        if x < e:
            continue
        days.append(k)
        es.append(e)
        sides.append(float(side))
        sps.append(US.stop_price(D["o"][e], side, atr))
        xs.append(x)
    p = I.sim(D["o"], D["h"], D["lo"], D["c"], np.array(es, np.int64), np.array(sides), np.array(sps),
              np.full(len(es), np.nan), np.array(xs, np.int64), cost)
    ref = next(g for g in I.idea_anchor(D) if g[0] == CFG)
    _, rdays, re_, rside, rsd, rtgt, rx = ref
    sp, tp = I.bracket(D, re_, rside.astype(float), rsd, rtgt)
    rp = I.sim(D["o"], D["h"], D["lo"], D["c"], re_.astype(np.int64), rside.astype(float), sp,
               np.asarray(tp, float), rx.astype(np.int64), cost)
    same_days = np.array_equal(np.array(days), rdays)
    print(f"script replay {len(p)} trades, ideas.py {len(rp)}; same days {same_days}; "
          f"identical P&L {int(np.isclose(p, rp).sum()) if same_days else 'n/a'}/{len(p)}")
    dts = pd.to_datetime(D["dates"][days])
    for lab, m in (("2016-2023", dts < "2024"), ("2024-2026", dts >= "2024"), ("all", np.ones(len(p), bool)),
                   ("long", np.array(sides) > 0), ("short", np.array(sides) < 0)):
        q = p[m]
        print(f"  {lab:10s} n {len(q):3d} win {(q > 0).mean() * 100:4.1f}% PF {q[q > 0].sum() / -q[q < 0].sum():4.2f} "
              f"avg {q.mean():+.3f}%")
    eq = np.cumsum(p)
    print(f"  worst {p.min():.2f}%, best {p.max():.2f}%, max DD {(np.maximum.accumulate(eq) - eq).max():.1f}% of price")
    run = best = 0
    for v in p:
        run = 0 if v > 0 else run + 1
        best = max(best, run)
    print(f"  longest losing run {best}; years: " + ", ".join(
        f"{y} {pd.Series(p[dts.year == y]).sum():+.1f}%" for y in sorted(set(dts.year))))


if __name__ == "__main__":
    main()

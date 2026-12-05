"""Replay strategies/commodities/natgas_pullback_4h.py's pure functions over the back-adjusted
NATURALGAS 4h candles and compare trade by trade with the research simulator (swing.sim).

Run:  uv run python backtesting/gold_swing/check_natgas_logic.py [NAME]
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swing as S  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "ng", HERE.parents[1] / "strategies" / "commodities" / "natgas_pullback_4h.py")
NG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NG)


def replay(b: pd.DataFrame):
    """Event loop as the live script runs it: decide at a candle close, fill at the next open."""
    ind = NG.indicators(b["close"])
    o = b["open"].to_numpy(float)
    out = []
    pos = None
    pending = None
    for i in range(len(b)):
        if pending is not None:  # fill at this candle's open
            kind, side = pending
            if kind == "entry":
                pos = {"side": side, "entry": o[i], "ei": i}
            else:
                out.append((pos["ei"], pos["side"], pos["entry"], o[i]))
                pos = None
            pending = None
        if i == len(b) - 1:
            break
        r = ind.iloc[i]
        if pos is not None:
            if NG.exit_signal(pos["side"], r["rsi"], i - pos["ei"] + 1):
                pending = ("exit", 0)
            continue
        sig = NG.entry_signal(r["close"], r["sma"], r["rsi"])
        if sig:
            pending = ("entry", sig)
    return out


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "NATURALGAS"
    b = S.bars(S.continuous(name), "4h")
    trades = replay(b)
    p_live = np.array([s * (x - e) / e * 100 - S.COST for _, s, e, x in trades])
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    a = S.atr(h, lo, c)
    sma, rsi = S.sma(c, NG.TREND_SMA), S.rsi(c, NG.RSI_PERIOD)
    el, es = (c > sma) & (rsi < NG.RSI_ENTRY), (c < sma) & (rsi > 100 - NG.RSI_ENTRY)
    xl, xs = rsi > NG.RSI_EXIT, rsi < 100 - NG.RSI_EXIT
    p_sim, ei = S.sim(o, h, lo, c, a, el, es, xl, xs, 0.0, 0.0, 0.0, NG.MAX_CANDLES, S.COST)
    n = min(len(p_sim), len(p_live))
    same = int(np.isclose(p_sim[:n], p_live[:n], atol=1e-9).sum())
    print(f"{name}: script replay {len(p_live)} trades, simulator {len(p_sim)}; identical P&L {same}/{n}")
    idx = pd.to_datetime(pd.Index(b.index).normalize())
    dt = idx[[t[0] for t in trades]]
    sides = np.array([t[1] for t in trades])
    for label, m in (("all", np.ones(len(p_live), bool)), ("long", sides > 0), ("short", sides < 0),
                     ("2016-2023", dt < "2024-01-01"), ("2024-2026", dt >= "2024-01-01")):
        q = p_live[m]
        gl = -q[q < 0].sum()
        print(f"  {label:10s} n {len(q):4d}  win {(q > 0).mean() * 100:5.1f}%  PF {q[q > 0].sum() / gl:5.2f}  "
              f"total {q.sum():6.1f}%")
    eq = np.cumsum(p_live)
    print(f"  worst trade {p_live.min():.1f}%, max drawdown {(np.maximum.accumulate(eq) - eq).max():.1f}% of price")
    last = b.index[-1]
    r = NG.indicators(b["close"]).iloc[-1]
    print(f"  last candle {last}: close {r['close']:.2f} SMA{NG.TREND_SMA} {r['sma']:.2f} RSI{NG.RSI_PERIOD} "
          f"{r['rsi']:.0f}, signal {NG.entry_signal(r['close'], r['sma'], r['rsi'])}")


if __name__ == "__main__":
    main()

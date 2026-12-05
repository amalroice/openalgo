"""Replay strategies/commodities/gold_swing_donchian.py's own logic on 10 years of gold and
compare trade by trade with the research engine (swing.sim, 1h DON n55 trail4.0 LS).

Run:  uv run python backtesting/gold_swing/check_live_logic.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import swing as S  # noqa: E402

spec = importlib.util.spec_from_file_location("gs", REPO / "strategies/commodities/gold_swing_donchian.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def replay(bars):
    atr = G.atr_series(bars)
    o, h, lo, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = atr.to_numpy()
    trades, pos, i, n = [], None, 0, len(bars)
    while i < n:
        if pos is not None:  # candle i: stop check, then raise the trail at its close
            side, entry, trail, ei = pos
            hit = lo[i] <= trail if side > 0 else h[i] >= trail
            if hit:
                ex = (min(o[i], trail) if side > 0 else max(o[i], trail)) if i > ei else trail
                trades.append((ei, side * (ex - entry) / entry * 100 - S.COST))
                pos = None
            else:
                nt = G.trail_from(c[i], a[i], side)
                pos = (side, entry, max(trail, nt) if side > 0 else min(trail, nt), ei)
        if pos is None and i + 1 < n:
            sig = G.signal_at(bars, i)
            if sig:
                pos = (sig, o[i + 1], G.trail_from(c[i], a[i], sig), i + 1)
        i += 1
    if pos is not None:
        side, entry, _, ei = pos
        trades.append((ei, side * (c[-1] - entry) / entry * 100 - S.COST))
    return trades


def main() -> None:
    d = S.continuous("GOLD")
    bars = G.hourly_bars(d[["open", "high", "low", "close"]])
    ref = S.bars(d, "1h")
    assert np.allclose(bars["close"].to_numpy(), ref["close"].to_numpy()), "hourly candles differ"
    t = replay(bars)
    o, h, lo, c = (ref[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = S.atr(h, lo, c)
    hh = ref["high"].rolling(55).max().shift().to_numpy()
    ll = ref["low"].rolling(55).min().shift().to_numpy()
    no = np.zeros(len(c), bool)
    p, ei = S.sim(o, h, lo, c, a, c > hh, c < ll, no, no, 4.0, 0.0, 0.0, 0, S.COST)
    rp = np.array([x[1] for x in t])
    re = np.array([x[0] for x in t])
    same = len(rp) == len(p) and np.array_equal(re, ei) and np.allclose(rp, p)
    pf = lambda q: q[q > 0].sum() / -q[q < 0].sum()  # noqa: E731
    print(f"strategy-file replay: {len(rp)} trades, win {np.mean(rp > 0) * 100:.1f}%, PF {pf(rp):.2f}")
    print(f"research engine:      {len(p)} trades, win {np.mean(p > 0) * 100:.1f}%, PF {pf(p):.2f}")
    print("IDENTICAL trade for trade" if same else "DIFFERENT")
    if not same:
        k = next((j for j in range(min(len(re), len(ei))) if re[j] != ei[j] or abs(rp[j] - p[j]) > 1e-9), None)
        print("first difference at trade", k, re[k] if k is not None else "", ei[k] if k is not None else "")


if __name__ == "__main__":
    main()

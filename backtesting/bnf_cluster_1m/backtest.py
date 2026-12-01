"""BANKNIFTY 1-minute cluster breakout - box-size sweep (research, 2026-12-01).

The SENSEX cluster breakout mechanic moved to BANKNIFTY 1m candles:
    1. Cluster: >= MIN_CANDLES consecutive completed 1m candles inside one box
       whose height (highest high - lowest low) is <= box_pct of price. The box
       grows while new candles fit; when one does not, the oldest drop off.
    2. Signal: the first candle that CLOSES above the box (short: below it)
       AND has zero wick on the breakout side: long close == high,
       short close == low (user rule).
    3. Entry: next bar open. Stop: the opposite box edge, tightened to
       2.5 x ATR(14, 1m) if that is closer. Stops fill at the level; a bar that
       touches the stop is a stop.
    4. Exit variants (see EXITS): the SENSEX trail (0.5% behind best, 0.2%
       steps), a box-scaled trail, or a 2R target with the box stop.
    5. Entries 09:30..14:30, max 2 a day, one position at a time, square-off
       15:00 at the last close before it. Optional VIX > 13 gate.
No NIFTY breadth gate: daily breadth only exists from 2023-12 for this data.

Data: workspace/indicators/data/bnf1m/BANKNIFTY.parquet (2020-10..2026-11).
Run: uv run python backtesting/bnf_cluster_1m/backtest.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "workspace/indicators/data/bnf1m/BANKNIFTY.parquet"
VIX = ROOT / "workspace/indicators/data/long2016/INDIAVIX_NSE_INDEX.parquet"
OUT = Path(__file__).resolve().parent

MIN_CANDLES = 4
MAX_RISK_ATR = 2.5
MAX_TRADES = 2
ENTRY_FROM, ENTRY_TO, SQUARE_OFF = 9 * 60 + 30, 14 * 60 + 30, 15 * 60
COST = 5.0  # index points a trade, round trip
BOXES = (0.0005, 0.0007, 0.0010, 0.0012, 0.0015)
# name -> (trail_dist, trail_step, target_r); trail values as a fraction of
# entry, "2box"/"1box" = multiples of the box_pct being tested
EXITS = {
    "sensex trail 0.5/0.2%": (0.005, 0.002, None),
    "box trail 2x/1x box": ("2box", "1box", None),
    "2R target": (None, None, 2.0),
}


def load():
    b = pd.read_parquet(DATA).sort_index()
    b = b[~b.index.duplicated(keep="last")]
    b = b[b.index.dayofweek < 5]
    m = b.index.hour * 60 + b.index.minute
    b = b[(m >= 9 * 60 + 15) & (m <= 15 * 60 + 29)][["open", "high", "low", "close"]].copy()
    prev = b.close.shift(1)
    tr = pd.concat([b.high - b.low, (b.high - prev).abs(), (b.low - prev).abs()], axis=1).max(
        axis=1
    )
    b["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    v = pd.read_parquet(VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)  # a 5m VIX bar is known at its end
    b["vix"] = v.reindex(b.index, method="ffill")
    days = []
    for d, g in b.groupby(b.index.date):
        if len(g) < 300:
            continue
        days.append(
            (
                d,
                (g.index.hour * 60 + g.index.minute).to_numpy(),
                g.open.to_numpy(float),
                g.high.to_numpy(float),
                g.low.to_numpy(float),
                g.close.to_numpy(float),
                g.atr.to_numpy(float),
                g.vix.to_numpy(float),
                g.index,
            )
        )
    return days


def run(days, box_pct, exit_name, wick0=True, vix_min=None):
    dist, step, tgt_r = EXITS[exit_name]
    if dist == "2box":
        dist, step = 2 * box_pct, box_pct
    rows = []
    for d, mins, op, hi, lo, cl, atr, vix, idx in days:
        n = len(cl)
        start, pos, taken = 0, None, 0
        for i in range(n):
            if mins[i] >= SQUARE_OFF:
                if pos:
                    rows.append(_close(pos, cl[i - 1], "eod", i - 1, idx))
                    pos = None
                break
            if pos:
                lg = pos["long"]
                if (lo[i] <= pos["stop"]) if lg else (hi[i] >= pos["stop"]):
                    rows.append(_close(pos, pos["stop"], "stop", i, idx))
                    pos, start = None, i + 1
                    continue
                if pos["target"] is not None and (
                    (hi[i] >= pos["target"]) if lg else (lo[i] <= pos["target"])
                ):
                    rows.append(_close(pos, pos["target"], "target", i, idx))
                    pos, start = None, i + 1
                    continue
                if lg:
                    pos["best"] = max(pos["best"], hi[i])
                    mfe = pos["best"] - pos["entry"]
                else:
                    pos["best"] = min(pos["best"], lo[i])
                    mfe = pos["entry"] - pos["best"]
                if dist is not None:
                    k = int(mfe // (step * pos["entry"]))
                    if k >= 1:
                        off = k * step * pos["entry"] - dist * pos["entry"]
                        lvl = pos["entry"] + off if lg else pos["entry"] - off
                        pos["stop"] = max(pos["stop"], lvl) if lg else min(pos["stop"], lvl)
                continue
            # the box height is checked on EVERY bar, as the live scan() does
            # (the first version skipped it for 4 bars after a day start or an
            # exit, which let over-tall boxes through)
            ready = i - start >= MIN_CANDLES and i + 1 < n
            if ready:
                bh, bl = hi[start:i].max(), lo[start:i].min()
                direction = 1 if cl[i] > bh else -1 if cl[i] < bl else 0
            while (
                start < i and hi[start : i + 1].max() - lo[start : i + 1].min() > box_pct * cl[i]
            ):
                start += 1
            if not ready or not direction:
                continue
            if wick0 and ((hi[i] != cl[i]) if direction == 1 else (lo[i] != cl[i])):
                continue
            if not (ENTRY_FROM <= mins[i + 1] <= ENTRY_TO) or taken >= MAX_TRADES:
                continue
            if vix_min is not None and not (vix[i] > vix_min):
                continue
            entry = op[i + 1]
            cap = MAX_RISK_ATR * atr[i]
            if direction == 1:
                stop = max(bl, entry - cap)
                if entry <= stop:
                    continue
            else:
                stop = min(bh, entry + cap)
                if entry >= stop:
                    continue
            risk = abs(entry - stop)
            target = None if tgt_r is None else entry + direction * tgt_r * risk
            pos = {
                "date": d,
                "long": direction == 1,
                "i": i + 1,
                "entry": entry,
                "stop": stop,
                "risk": risk,
                "target": target,
                "best": entry,
                "box": bh - bl,
            }
            taken += 1
    t = pd.DataFrame(rows)
    if not t.empty:
        t["gross"] = np.where(t.dir.eq("long"), t.exit - t.entry, t.entry - t.exit)
        t["net"] = t.gross - COST
    return t


def _close(pos, px, why, j, idx):
    return {
        "date": pos["date"],
        "dir": "long" if pos["long"] else "short",
        "entry_time": idx[pos["i"]],
        "exit_time": idx[j],
        "entry": pos["entry"],
        "exit": px,
        "init_risk": pos["risk"],
        "box_pts": pos["box"],
        "why": why,
    }


def _pf(net):
    loss = net[net <= 0].sum()
    return round(net[net > 0].sum() / abs(loss), 2) if loss else np.inf


def stats(t, weeks):
    if t.empty:
        return {"trades": 0}
    curve = t.net.cumsum()
    yrs = t.groupby(pd.to_datetime(t.date).dt.year).net.sum()
    recent = pd.to_datetime(t.date) >= pd.Timestamp("2025-12-01")
    return {
        "trades": len(t),
        "per_wk": round(len(t) / weeks, 2),
        "win%": round(100 * (t.net > 0).mean(), 1),
        "PF": _pf(t.net),
        "PF@10": _pf(t.gross - 10),
        "net": round(t.net.sum()),
        "avg": round(t.net.mean(), 1),
        "risk": round(t.init_risk.mean(), 1),
        "maxDD": round(float((curve - curve.cummax()).min())),
        "yrs+": f"{(yrs > 0).sum()}/{len(yrs)}",
        "PF_1y": _pf(t.net[recent]),
    }


if __name__ == "__main__":
    days = load()
    weeks = (pd.Timestamp(days[-1][0]) - pd.Timestamp(days[0][0])).days / 7
    print(f"{len(days)} sessions {days[0][0]}..{days[-1][0]}")
    res = []
    for box in BOXES:
        for ex in EXITS:
            for wick0 in (True, False):
                for vix_min in (None, 13.0):
                    t = run(days, box, ex, wick0, vix_min)
                    res.append(
                        {
                            "box": f"{box * 100:.2f}%",
                            "exit": ex,
                            "wick0": wick0,
                            "vix": ">13" if vix_min else "-",
                            **stats(t, weeks),
                        }
                    )
                    if wick0 and vix_min is None:
                        t.to_csv(OUT / f"trades_box{box * 100:.2f}_{ex.split()[0]}.csv", index=False)
        print(pd.DataFrame(res[-4 * len(EXITS) :]).to_string(index=False), flush=True)
    pd.DataFrame(res).to_csv(OUT / "sweep.csv", index=False)

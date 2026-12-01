"""Replay strategies/scripts/banknifty_cluster_1m.py on history and compare with the backtest.

Drives the script's own scan(), day_position(), atr_now(), open_position(),
manage_bars() and close_position() bar by bar with a fake client (index price =
next bar open, no option quotes), then matches the trades against
research_loss.py's selection for the same period.

Run: uv run python backtesting/bnf_cluster_1m/replay_script.py [start] [end]
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import check_win50 as C
import research as R
import research_loss as RL

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bnf1m", ROOT / "strategies/scripts/banknifty_cluster_1m.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.log = lambda *_a, **_k: None


class Fake:
    price = None

    def quotes(self, symbol, exchange):
        return {"status": "success", "data": {"ltp": self.price}}


def replay(b1, vix, start, end):
    days = sorted({d for d in b1.index.date if start <= d <= end})
    client = Fake()
    S.resolve_leg = lambda *_a, **_k: None
    rows = []
    for day in days:
        prior = b1[(b1.index.date < day) & (b1.index.date >= day - timedelta(days=S.ATR_WARMUP_DAYS))]
        bars = b1[b1.index.date == day]
        state = S.fresh_day({}, str(day))
        for i in range(len(bars)):
            frame = bars.iloc[: i + 1]
            stamp = frame.index[-1]
            nxt = bars["open"].iloc[i + 1] if i + 1 < len(bars) else float(frame["close"].iloc[-1])
            if state.get("position"):
                S.manage_bars(client, state, frame)
                if state.get("position") and (stamp + timedelta(minutes=1)).time() >= S.SQUARE_OFF:
                    S.close_position(client, state, float(frame["close"].iloc[-1]), "square-off",
                                     stamp.to_pydatetime())
                if state.get("position"):
                    continue
                if state["closed"] and "rec" not in state["closed"][-1]:
                    state["closed"][-1]["rec"] = 1
            if (stamp + timedelta(minutes=1)).time() >= S.SQUARE_OFF:
                break
            begin = 0
            if state.get("cluster_from"):
                begin = int((frame.index < pd.Timestamp(state["cluster_from"])).sum())
            sig, _ = S.scan(frame, begin)
            if not sig or i + 1 >= len(bars):
                continue
            long = sig["direction"] == "long"
            entry_bar = S.next_bar_start(stamp.to_pydatetime())
            if not (S.NO_NEW_ENTRY_BEFORE <= entry_bar.time() <= S.NO_NEW_ENTRY_AFTER):
                continue
            if state["trades"] >= S.MAX_TRADES_PER_DAY:
                continue
            atr = S.atr_now(prior, frame)
            box = sig["high"] - sig["low"]
            rng = float(frame["high"].iloc[-1] - frame["low"].iloc[-1])
            dpos = S.day_position(frame, long)
            v = vix.asof(stamp + timedelta(minutes=1))
            if atr is None or rng < S.MIN_BAR_ATR * atr or not (S.MIN_BOX_ATR * atr <= box <= S.MAX_BOX_ATR * atr):
                continue
            if dpos is None or dpos < S.MIN_DAY_POSITION or not v > S.VIX_MIN:
                continue
            client.price = float(nxt)
            S.open_position(client, state, sig, stamp, float(frame["close"].iloc[-1]), atr)
            if state.get("position"):
                state["position"]["entry_time"] = entry_bar.isoformat()
        for t in state["closed"]:
            rows.append({"entry_time": pd.Timestamp(t["entry_time"]), "dir": t["direction"],
                         "net": t["gross"] - S.COST_PTS, "why": t["why"]})
    return pd.DataFrame(rows)


def backtest(start, end):
    B = C.setup()
    P = C.PICK
    t = C.cands(B, P["box"])
    keep = ((t["wick"] <= P["wick"]) & (t["bar_atr"] >= P["bar_atr"]) & (t["daypos"] >= P["daypos"])
            & (t["box_atr"] <= P["box_atr"]) & (t["box_atr"] >= 1.08) & (t["vix"] > P["vix"]))
    ex = np.array([(2.0, .75, .25, 15, .1, 0, 0, 20, 1.0, 0)], float)
    g, xb = RL.simulate(t["ci"], t["cd"], t["cbh"], t["cbl"], B["day"], B["mins"], B["o"], B["h"], B["l"],
                        B["c"], B["atr"], ex, R.SQUARE_OFF, R.MAX_RISK_ATR)
    cday, emin = B["day"][t["ci"]], B["mins"][t["ci"] + 1]
    take = R.select(t["ci"], t["cs"], cday, emin, keep, xb[0], 2, P["entry_to"])
    df = pd.DataFrame({"entry_time": B["idx"][t["ci"][take] + 1], "net": g[0][take] - 10,
                       "date": B["days"][cday[take]]})
    return df[(df.date >= start) & (df.date <= end)]


if __name__ == "__main__":
    start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-01-01").date()
    end = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-11-30").date()
    b1 = R.load_1m()
    vix = pd.read_parquet(R.VIX).sort_index()
    vix = vix[~vix.index.duplicated(keep="last")].close
    vix.index = vix.index + pd.Timedelta(minutes=5)
    s = replay(b1, vix, start, end)
    b = backtest(start, end)
    m = s.merge(b, on="entry_time", how="outer", suffixes=("_script", "_bt"), indicator=True)
    print(f"script {len(s)} trades, net {s.net.sum():+.1f} | backtest {len(b)} trades, net {b.net.sum():+.1f}")
    print(m["_merge"].value_counts().to_string())
    both = m[m["_merge"] == "both"]
    diff = both[(both.net_script - both.net_bt).abs() > 0.01]
    print(f"matched trades with a different result: {len(diff)}")
    if len(diff) or (m["_merge"] != "both").any():
        print(m[(m["_merge"] != "both") | ((m.net_script - m.net_bt).abs() > 0.01)].head(20).to_string())

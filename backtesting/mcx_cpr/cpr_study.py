"""Standalone CPR study on MCX gold and silver futures (1m bars, previous full MCX session levels).

Levels from the previous kept day (same contract segment): P=(H+L+C)/3, BC=(H+L)/2, TC=2P-BC
(swapped so TC>=BC), R1=2P-L, S1=2P-H, R2=P+(H-L), S2=P-(H-L), plus PDH/PDL for comparison.

Part A, day types: CPR width vs the previous 20 days (narrow = bottom 30%, wide = top 30%);
day range in daily ATRs and trend-day share (close in the outer 20% of the day's range).
Part B, open location: open above TC / inside / below BC -> share of days closing beyond the open
in that direction, and share closing beyond the CPR.
Part C, first touch of each level: approach side from the previous 1m close (or the open).
From the touch, which comes first: X past the level (break) or X back away (bounce),
X = k x daily ATR. Same measure at 7 random levels a day drawn uniformly in [S2, R2]
(control). Bars hitting both are dropped.
Part D, trades: bounce = enter at the level on first touch, toward the approach side;
break = enter at the first 1m close beyond the level after the touch. Stop and target both
X (1:1), exit at the session end otherwise. Cost 0.025% round trip. Win% and PF by window
(train 2016-2023, test 2024-2026) and by session (IN before 17:00 IST, EVE after).

Run:  uv run python backtesting/mcx_cpr/cpr_study.py GOLD SILVER
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
READY = REPO / "workspace/indicators/data/mcx/ready"
OUT = Path(__file__).resolve().parent / "out"
COST = 0.025  # percent round trip
KS = (0.15, 0.25, 0.4)
LEVELS = ["S2", "S1", "BC", "P", "TC", "R1", "R2", "PDL", "PDH"]
rng = np.random.default_rng(7)


def load(name):
    d = pd.read_parquet(READY / f"{name}_1m.parquet")
    d = d[d["keep"]]
    days = []
    for day, g in d.groupby(d.index.date):
        if len(g) < 300:
            continue
        m = (g.index.hour - 9) * 60 + g.index.minute
        days.append({"day": day, "seg": int(g["seg"].iloc[0]), "m": np.asarray(m), "o": g["open"].to_numpy(float),
                         "h": g["high"].to_numpy(float), "l": g["low"].to_numpy(float), "c": g["close"].to_numpy(float)})
    return days


def first_hit(up_cond, dn_cond):
    """Index of first True in each; len if none."""
    n = len(up_cond)
    a = int(np.argmax(up_cond)) if up_cond.any() else n
    b = int(np.argmax(dn_cond)) if dn_cond.any() else n
    return a, b


def touch_events(x, lv, name, side_hint=None):
    o, h, lo, c = x["o"], x["h"], x["l"], x["c"]
    hit = (lo <= lv) & (h >= lv)
    if not hit.any():
        return None
    i = int(np.argmax(hit))
    ref = o[0] if i == 0 else c[i - 1]
    if ref == lv:
        return None
    side = 1 if ref > lv else -1  # +1: came from above, level acts as support
    return i, side


def outcome(x, i, lv, side, X):
    """+1 bounce first, -1 break first, 0 neither / ambiguous. From the bar after the touch."""
    h, lo = x["h"][i + 1:], x["l"][i + 1:]
    if side > 0:
        a, b = first_hit(h >= lv + X, lo <= lv - X)
    else:
        a, b = first_hit(lo <= lv - X, h >= lv + X)
    if a == b:
        return 0
    return 1 if a < b else -1


def trade(x, start, entry, side, X):
    """1:1 trade from bar start (exclusive of the fill bar's earlier part); returns pct pnl."""
    h, lo, c = x["h"][start:], x["l"][start:], x["c"]
    tp, sp = entry + side * X, entry - side * X
    if side > 0:
        a, b = first_hit(h >= tp, lo <= sp)
    else:
        a, b = first_hit(lo <= tp, h >= sp)
    if b <= a and b < len(h):
        ex = sp
    elif a < len(h):
        ex = tp
    else:
        ex = c[-1]
    return side * (ex - entry) / entry * 100 - COST


def study(name):
    days = load(name)
    rows, drows = [], []
    hist_w = []
    atrs = []
    prev = None
    for x in days:
        H, L, C = x["h"].max(), x["l"].min(), x["c"][-1]
        ok = prev is not None and prev["seg"] == x["seg"] and (x["day"] - prev["day"]).days <= 4
        if prev is not None:
            pH, pL, pC = prev["h"].max(), prev["l"].min(), prev["c"][-1]
            atrs.append((pH - pL) / pC * 100)  # daily range %, average of 14 = "daily ATR"
        prev = x
        if not ok or len(atrs) < 15:
            continue
        atr_pct = float(np.mean(atrs[-14:]))
        P = (pH + pL + pC) / 3
        BC, TC = (pH + pL) / 2, 2 * P - (pH + pL) / 2
        BC, TC = min(BC, TC), max(BC, TC)
        lv = {"S2": P - (pH - pL), "S1": 2 * P - pH, "BC": BC, "P": P, "TC": TC, "R1": 2 * P - pL,
              "R2": P + (pH - pL), "PDL": pL, "PDH": pH}
        width = (TC - BC) / P * 100
        hist_w.append(width)
        o0 = x["o"][0]
        span = H - L
        trend_day = span > 0 and (C >= H - 0.2 * span or C <= L + 0.2 * span)
        wclass = "mid"
        if len(hist_w) > 20:
            past = np.array(hist_w[-21:-1])
            pr = (past < width).mean()
            wclass = "narrow" if pr <= 0.3 else ("wide" if pr >= 0.7 else "mid")
        opos = "above" if o0 > TC else ("below" if o0 < BC else "inside")
        drows.append({"day": x["day"], "wclass": wclass, "range_atr": span / o0 * 100 / atr_pct,
                      "trend_day": trend_day, "opos": opos,
                      "close_dir": np.sign(C - o0), "close_vs_cpr": "above" if C > TC else ("below" if C < BC else "inside")})
        Xs = {k: k * atr_pct / 100 * o0 for k in KS}
        ctrl = rng.uniform(lv["S2"], lv["R2"], 7)
        items = list(lv.items()) + [("RAND", v) for v in ctrl]
        for nm, L0 in items:
            te = touch_events(x, L0, nm)
            if te is None:
                continue
            i, side = te
            sess = "IN" if x["m"][i] < 480 else "EVE"
            # break entry: first 1m close beyond the level, after the touch
            beyond = (x["c"][i:] - L0) * side < 0
            bi = i + int(np.argmax(beyond)) if beyond.any() else -1
            for k, X in Xs.items():
                r = {"day": x["day"], "lvl": nm, "side": side, "sess": sess, "k": k, "wclass": wclass,
                     "out": outcome(x, i, L0, side, X),
                     "bounce": trade(x, i + 1, L0, side, X) if i + 1 < len(x["c"]) else np.nan,
                     "brk": trade(x, bi + 1, x["c"][bi], -side, X) if 0 <= bi < len(x["c"]) - 1 else np.nan}
                rows.append(r)
    return pd.DataFrame(drows), pd.DataFrame(rows)


def pf(p):
    p = p.dropna()
    gl = -p[p < 0].sum()
    return p[p > 0].sum() / gl if gl > 0 else np.nan


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name in sys.argv[1:]:
        dd, ev = study(name)
        dd.to_csv(OUT / f"{name}_cpr_days.csv", index=False)
        ev.to_csv(OUT / f"{name}_cpr_touches.csv", index=False)
        dd["win"] = np.where(pd.to_datetime(dd["day"]) < "2024-01-01", "train", "test")
        ev["win"] = np.where(pd.to_datetime(ev["day"]) < "2024-01-01", "train", "test")
        print(f"\n===================== {name}: {len(dd)} days =====================")
        print("\nA. CPR width class -> day range (daily ATRs) and trend-day share")
        print(dd.groupby(["win", "wclass"]).agg(days=("day", "size"), range_atr=("range_atr", "mean"),
                                                 trend_day=("trend_day", "mean")).round(2).unstack(0))
        print("\nB. Open vs CPR -> close beyond open in that direction; close beyond CPR")
        g = dd[dd.opos != "inside"].copy()
        g["dir"] = np.where(g.opos == "above", 1, -1)
        g["with"] = g.close_dir == g["dir"]
        g["stay"] = g.close_vs_cpr == g.opos
        print(g.groupby(["win", "opos"]).agg(days=("day", "size"), close_with_open_side=("with", "mean"),
                                             close_still_beyond_cpr=("stay", "mean")).round(2))
        print("\nC. First touch: bounce share (bounce / (bounce + break)), k = 0.25 ATR; RAND = control")
        e = ev[(ev.k == 0.25) & (ev.out != 0)]
        t = e.assign(b=e.out > 0).groupby(["lvl", "win"])["b"].agg(["size", "mean"]).unstack(1)
        print(t.round(2).reindex(LEVELS + ["RAND"]))
        print("\nD. Trades 1:1 after cost: win% / PF by level, k, window (all sessions)")
        out = []
        for (lvl, k, w), q in ev.groupby(["lvl", "k", "win"]):
            out.append({"lvl": lvl, "k": k, "win": w, "n": q["bounce"].notna().sum(),
                        "bounce": f"{(q.bounce > 0).mean() * 100:.0f}%/{pf(q.bounce):.2f}",
                        "break": f"{(q.brk > 0).mean() * 100:.0f}%/{pf(q.brk):.2f}"})
        o = pd.DataFrame(out).set_index(["lvl", "k", "win"]).unstack(2)
        print(o.reindex(LEVELS + ["RAND"], level=0))
        print("\nD2. Session split, k = 0.25: bounce PF / break PF (train, test)")
        s = ev[ev.k == 0.25].groupby(["lvl", "sess", "win"]).agg(
            n=("bounce", "size"), bounce_pf=("bounce", pf), break_pf=("brk", pf)).round(2).unstack(2)
        print(s.reindex(LEVELS + ["RAND"], level=0))


if __name__ == "__main__":
    main()

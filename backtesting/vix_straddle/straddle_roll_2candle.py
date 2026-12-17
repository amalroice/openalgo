"""Roll the threatened straddle leg 200 points away on a NIFTY two-candle breakout. MODELLED options.

Rule (user, 2026-12-17): two consecutive 5m candles wholly above both VWAP and SMA(45), candle 2 closing
above candle 1's high -> buy back the CE, sell the CE 200 points higher. Mirror below the lines for the PE.
VWAP/SMA = the live NIFTY 2-candle frame (synthetic volume of the 50 stocks). Decided and filled on candle 2's
close, after the 10:00 entry and not after 14:45. Everything else is the live straddle; after a roll the
+25% premium stop is "day loss >= 25% of the entry premium" (the same thing until the first roll).

Pair    any     every qualifying pair            first   only the first two candles of a run
        live    first + the live strategy's filters (same colour, slope 6, close 20 past the line, c2 <= 50)
Rolls   once    each side at most once           every   each signal moves that side again

Run: uv run python backtesting/vix_straddle/straddle_roll_2candle.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import straddle_adjust as A

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robustness"))
import engines as E

Y2 = pd.Timestamp("2024-12-17")
J = A.J


def signals():
    """{pair kind: {candle 2 close time (naive IST): "c" or "p", the leg under threat}} and the frame's days."""
    f = E._nf_base()[0].copy()
    f.index = f.index.tz_localize(None)
    day = pd.Series(f.index.date, index=f.index)
    gap = pd.Series(f.index, index=f.index).diff() == pd.Timedelta(minutes=5)
    ok1 = (day == day.shift(1)) & gap
    slope = f.sma - f.sma.shift(6)
    out = {"any": {}, "first": {}, "live": {}}
    for leg, flag, sg in (("c", "above", 1), ("p", "below", -1)):
        on = f[flag].astype(bool)
        prev = on.shift(1, fill_value=False)
        brk = f.close > f.high.shift(1) if sg > 0 else f.close < f.low.shift(1)
        anyp = on & prev & ok1 & brk
        before = on.shift(2, fill_value=False) & (day == day.shift(2))
        first = anyp & ~before
        col = (sg * (f.close - f.open) > 0) & (sg * (f.close - f.open).shift(1) > 0)
        line = f.upper if sg > 0 else f.lower
        live = first & col & (sg * slope > 0) & (sg * (f.close - line) >= 20) & (f.high - f.low <= 50)
        for k, m in (("any", anyp), ("first", first), ("live", live)):
            out[k].update(dict.fromkeys(f.index[m] + pd.Timedelta(minutes=5), leg))
    return out, set(f.index.date)


def day(g, sig=None, act="roll", pts=200, every=False, rng=True, slip=1.0):
    """(net Rs, rolls made, exit reason) for one day."""
    q, tab, n = g["q"], {"c": g["c"], "p": g["p"]}, len(g["S"])
    hi, lo = q["o"] + q["e"], q["o"] - q["e"]
    legs = {"c": J, "p": J}
    cash = sold = tab["c"][0][J] + tab["p"][0][J]
    bought, orders, stop, why, used, end = 0.0, 2, 0.25 * cash, "time", {"c": 0, "p": 0}, None
    for i in range(1, n):
        if rng and (g["H"][i] >= hi or g["L"][i] <= lo):
            s = max(g["O"][i], hi) if g["H"][i] >= hi else min(g["O"][i], lo)
            end, why = 0.0, "range"
            for k, j in legs.items():
                iv = q["iv"][i] * g["sc"] * (1 + g["skew"] * (q["spot"] - g["ks"][j]) / q["spot"] * 100)
                end += float(A.SV.bs(s, g["ks"][j], q["tm"][i], iv, k == "c"))
            break
        if sum(tab[k][i][j] for k, j in legs.items()) - cash >= stop:
            why = "loss"
            break
        if i == n - 1:
            break
        k = sig.get(q["ct"][i]) if sig else None
        if k is None or g["late"][i] or k not in legs or (used[k] and not every):
            continue
        j = legs[k] + (1 if k == "c" else -1) * pts // A.STEP
        if not 0 <= j <= 2 * J:
            continue
        x = tab[k][i][legs[k]]
        cash, bought, orders = cash - x, bought + x, orders + 1
        used[k] += 1
        if act == "cut":
            del legs[k]
            if not legs:
                why = "both cut"
                break
            continue
        y = tab[k][i][j]
        legs[k] = j
        cash, sold, orders = cash + y, sold + y, orders + 1
    if end is None:
        end = sum(tab[k][i][j] for k, j in legs.items())
    cash, bought, orders = cash - end, bought + end, orders + len(legs)
    rs = ((cash - orders * slip) * A.LOT - 20 * orders - g["stt"] * (sold - slip * orders / 2) * A.LOT
          - 0.00035 * (sold + bought) * A.LOT)
    return rs, sum(used.values()), why


def run(G, slip=1.0, **kw):
    return pd.DataFrame([day(g, slip=slip, **kw) for g in G], columns=["rs", "adj", "why"], index=[g["q"]["day"] for g in G])


def line(r):
    s = A.st(r)
    return f"{s['net']:9,} PF {s['PF']:4.2f} win {s['win']:4.1f} DD {s['DD']:8,} worst {s['worst']:7,}"


def show(lab, t, base):
    d = t.rs - base.rs
    print(f"{lab:40s} rolled {100 * (t.adj > 0).mean():3.0f}% {line(t.rs)} t {A.tstat(d):5.2f} | 23+ {line(t.rs[t.index >= A.SPLIT])}"
          f" | 2y {line(t.rs[t.index >= Y2])} t {A.tstat(d[d.index >= Y2]):5.2f}")


def main():
    sig, have = signals()
    G = A.grid(A.SV.prepare())
    miss = [g for g in G if g["q"]["day"].date() not in have]
    G = [g for g in G if g["q"]["day"].date() in have]
    print("days", len(G), "dropped, no VWAP frame:", len(miss), [str(g["q"]["day"].date()) for g in miss][:10])
    base, chk = run(G), A.run(G)
    assert np.allclose(base.rs, chk.rs), "base differs from straddle_adjust"
    # The frame's closes must be the same bars the option model uses, at the same time.
    f = E._nf_base()[0]
    c = pd.Series(f.close.values, index=f.index.tz_localize(None) + pd.Timedelta(minutes=5))
    z = pd.concat([pd.Series(g["S"], index=g["q"]["ct"]) for g in G])
    dif = (z - c.reindex(z.index)).abs()
    print(f"close mismatch over 1 pt: {100 * (dif > 1).mean():.2f}% of bars, missing {100 * dif.isna().mean():.2f}%")

    print("\nVARIANTS (t = daily difference from live)")
    show("LIVE", base, base)
    res = {}
    for kind in sig:
        for ev in (False, True):
            for rg in (True, False):
                lab = f"{kind}, {'every' if ev else 'once'}, range {'keep' if rg else 'off'}"
                res[lab] = run(G, sig=sig[kind], every=ev, rng=rg)
                show(lab, res[lab], base)
    print("\nDISTANCE / ACTION (any, once, range keep)")
    for p in (50, 100, 150, 200, 300, 400):
        show(f"roll {p}", run(G, sig=sig["any"], pts=p), base)
    for kind in sig:
        show(f"cut the leg, {kind}", run(G, sig=sig[kind], act="cut"), base)
    cut5 = A.run(G, trig="move", lvl=0.5, act="cut", n=1)
    show("cut at 0.5 E (earlier idea)", cut5, base)

    u, uk = res["any, once, range keep"], {"sig": sig["any"]}
    hit = u.adj > 0
    d = (u.rs - base.rs)[hit]
    print(f"\nRolled days {hit.sum()}: live {base.rs[hit].sum():,.0f} -> roll {u.rs[hit].sum():,.0f}; better on "
          f"{100 * (d > 0).mean():.0f}%, mean gain {d[d > 0].mean():,.0f}, mean loss {d[d < 0].mean():,.0f}")
    print("live exits", base.why[hit].value_counts().to_dict(), " roll exits", u.why[hit].value_counts().to_dict())
    for w in ("time", "range", "loss"):
        m = hit & (base.why == w)
        print(f"  days live ended by {w:5s}: {m.sum():4d}  live {base.rs[m].sum():9,.0f}  roll {u.rs[m].sum():9,.0f}")
    print("\nSTRESS full / 2y")
    for lab, gk, sl in (("slip 0.5", {}, 0.5), ("slip 2", {}, 2.0), ("IV x0.9", {"sc": 0.9}, 1.0), ("IV x1.1", {"sc": 1.1}, 1.0),
                        ("skew 10%", {"skew": 0.1}, 1.0)):
        g = A.grid([y["q"] for y in G], **gk) if gk else G
        for nm, kw in (("live", {}), ("roll", uk)):
            t = run(g, slip=sl, **kw)
            print(f"  {lab:9s} {nm:5s} {line(t.rs)} | {line(t.rs[t.index >= Y2])}")
    cols = {"live": base, "roll once": u, "roll every": res["any, every, range keep"], "cut 0.5E": cut5}
    print("\nBY YEAR\n", pd.DataFrame({k: t.rs.groupby(t.index.year).sum().round() for k, t in cols.items()}).to_string())
    print("\nDEC 2026\n", pd.DataFrame({k: t.rs[t.index >= "2026-12-01"].round() for k, t in cols.items()}).to_string())


if __name__ == "__main__":
    main()

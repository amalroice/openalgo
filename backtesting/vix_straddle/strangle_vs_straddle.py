"""Short strangle on the 09:45-10:00 average VIX range vs the live 10:00 ATM straddle. MODELLED options.

Straddle (live rules): E from the 09:15 VIX bar, range = open +/- E, sell ATM at 10:00, exit on the
range, combined premium +25% at a 5m close, or 15:15.
Strangle (user, 2026-12-17): E from the mean VIX of the 09:45, 09:50 and 09:55 bars, range = centre +/- E,
sell the CE and PE at round-100 strikes nearest the range ends at 10:00. Exits are swept.
Both use the live day filter and, for the main table, exactly the same days.

Run: uv run python backtesting/vix_straddle/strangle_vs_straddle.py
"""

import sys
from datetime import date, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = ["x", "2016-10-01", "2026-12-16", "trading"]
import numpy as np
import pandas as pd
import straddle_bt as S
from scipy.special import ndtr

pd.set_option("display.width", 220)
S.CLOCK = "trading"
LOT, R = 65, 0.065
FIRST = date(2016, 10, 1)

b = S.C.spot_bars("NIFTY")
v = S.C.vix_series()
v = v[(v > 5) & (v < 100)]
v.index = v.index.tz_convert("Asia/Kolkata").tz_localize(None)
vi, vv = v.index.values, v.values
TR = set(b.index.date)
S.TRADING.update(TR)


def V(t):
    i = np.searchsorted(vi, np.datetime64(t), "right") - 1
    return vv[i] if i >= 0 else np.nan


def bs(s, k, t, iv, call):
    sd = iv * np.sqrt(t)
    d1 = (np.log(s / k) + (R + iv * iv / 2) * t) / sd
    df = np.exp(-R * t)
    if call:
        return s * ndtr(d1) - k * df * ndtr(d1 - sd)
    return k * df * ndtr(sd - d1) - s * ndtr(-d1)


_a = [float(S.C.bs(25500, k, 0.01, 0.15, c)) for k in (25300, 25700) for c in (True, False)]
_b = [float(bs(25500, k, 0.01, 0.15, c)) for k in (25300, 25700) for c in (True, False)]
assert np.allclose(_a, _b, atol=0.05), (_a, _b)


def prepare():
    """Per-day arrays from the 10:00 entry on, for days that pass the live day filter."""
    out, prev = [], None
    for d, g in b.groupby(b.index.date):
        rng = float(g.high.max() - g.low.min())
        p, prev = prev, rng
        if d < FIRST or p is None or len(g) < 60:
            continue
        ix = g.index.tz_localize(None)
        o, v0 = float(g.open.iloc[0]), V(ix[0])
        e = o * v0 / 100 / 252**0.5
        if not e == e:
            continue
        H, L, O, C = (g[k].to_numpy(float) for k in ("high", "low", "open", "close"))
        ct = [t + timedelta(minutes=5) for t in ix]
        k0 = next((i for i, t in enumerate(ct) if t.time() >= time(10, 0)), None)
        if k0 is None or ct[k0].time() != time(10, 0):
            continue
        day = pd.Timestamp(d)
        va = [vv[i] for i in range(np.searchsorted(vi, np.datetime64(day + timedelta(hours=9, minutes=45))),
                                   np.searchsorted(vi, np.datetime64(day + timedelta(hours=10))))]
        x = S.weekly_expiry(day, TR)
        n = next((i for i, t in enumerate(ct) if t.time() >= time(15, 15)), len(ct) - 1)
        sl = range(k0, n + 1)
        out.append(dict(
            day=day, o=o, e=e, spot=C[k0], va=np.mean(va) if va else np.nan, nva=len(va),
            H=H[k0:n + 1], L=L[k0:n + 1], O=O[k0:n + 1], C=C[k0:n + 1],
            t=np.array([S.t_years(ct[i], x) for i in sl]),
            tm=np.array([S.t_years(ct[i] - timedelta(minutes=2.5), x) for i in sl]),
            iv=np.array([max(V(ct[i] - timedelta(minutes=5)), 5) / 100 for i in sl]),
            ct=[ct[i] for i in sl], exp=x.date() == d,
            filt=p <= 1.6 * e and H[0] - L[0] <= 0.4 * e,
            inside=not (H[1:k0 + 1].max() >= o + e or L[1:k0 + 1].min() <= o - e)))
    return out


def price(q, kc, kp, s, i, mid, sc, skew):
    """Combined premium; skew = vol points (fraction of IV per 1% OTM) added to puts, taken from calls."""
    t, iv = (q["tm"] if mid else q["t"])[i], q["iv"][i] * sc
    f = lambda k: 1 + skew * (q["spot"] - k) / q["spot"] * 100  # noqa: E731
    return bs(s, kc, t, iv * f(kc), True) + bs(s, kp, t, iv * f(kp), False)


def run(D, kind, centre="open", stop_e=1.0, prem=0.25, sc=1.0, skew=0.0, filt=True, inside=True, slip=1.0, mult=1.0):
    rows = []
    for q in D:
        if (filt and not q["filt"]) or (inside and not q["inside"]) or not q["nva"]:
            continue
        s0 = q["spot"]
        if kind == "straddle":
            kc = kp = round(s0 / 50) * 50
            c, e = q["o"], q["e"]
        else:
            c = q["o"] if centre == "open" else s0
            e = c * q["va"] / 100 / 252**0.5
            kc, kp = round((c + mult * e) / 100) * 100, round((c - mult * e) / 100) * 100
        hi, lo = (c + stop_e * e, c - stop_e * e) if stop_e else (np.inf, -np.inf)
        if s0 >= hi or s0 <= lo:
            continue
        pin = float(price(q, kc, kp, s0, 0, False, sc, skew))
        n = len(q["C"])
        al = np.arange(n)
        path = price(q, kc, kp, q["C"], al, False, sc, skew)
        hitr = (q["H"] >= hi) | (q["L"] <= lo)
        hitp = path >= (1 + prem) * pin if prem else np.zeros(n, bool)
        hitr[0] = hitp[0] = False
        hit = np.flatnonzero(hitr | hitp)
        j, why = (int(hit[0]), "range" if hitr[hit[0]] else "premium") if len(hit) else (n - 1, "time")
        if why == "range":
            s = max(q["O"][j], hi) if q["H"][j] >= hi else min(q["O"][j], lo)
            po = float(price(q, kc, kp, s, j, True, sc, skew))
        else:
            po = float(path[j])
        a, z = max(pin - 2 * slip, 0), po + 2 * slip
        stt = 0.0015 if q["day"] >= pd.Timestamp("2026-04-01") else 0.001
        rs = (a - z) * LOT - 80 - stt * a * LOT - 0.00035 * (a + z) * LOT
        rows.append((q["day"], kc, kp, pin, po, why, str(q["ct"][j].time())[:5], rs, q["exp"]))
    return pd.DataFrame(rows, columns="day kc kp in_ out why t rs exp".split())


def st(x):
    r = x.rs
    if not len(r):
        return "n 0"
    eq = r.cumsum()
    dd = min((eq - eq.cummax().clip(lower=0)).min(), 0)
    loss = -r[r < 0].sum()
    return (f"n {len(r):4d} win {100 * (r > 0).mean():4.1f} PF {r[r > 0].sum() / loss if loss else np.inf:4.2f} "
            f"net {r.sum():9,.0f} avg {r.mean():6,.0f} DD {dd:8,.0f} worst {r.min():7,.0f} prem {x.in_.mean():4.0f}")


WIN = (("10y", "2016-10-01"), ("2y", "2024-12-17"), ("1y", "2025-12-17"))


def show(lab, t):
    for w, a in WIN:
        print(f"  {lab if w == '10y' else '':46s} {w:>3s} {st(t[t.day >= a])}")


def main():
    D = prepare()
    print("days", len(D), "filter pass", sum(q["filt"] for q in D), "no 09:45-10:00 VIX", sum(not q["nva"] for q in D),
          "VIX bars in window", pd.Series([q["nva"] for q in D]).value_counts().to_dict())
    live = run(D, "straddle")
    print("\nLIVE STRADDLE (check: start_time.py 10:00 = PF 1.70, 5.96L, DD -24k)")
    show("ATM, open +/- 1 E, +25%, 15:15", live)
    print("\nSTRANGLE, same day filter")
    best = {}
    for centre in ("open", "spot"):
        for lab, kw in (("live exits: range + 25%", {}), ("range + 50%", {"prem": 0.5}), ("range + 100%", {"prem": 1.0}),
                        ("range only", {"prem": None}), ("premium 50% only", {"stop_e": None, "prem": 0.5}),
                        ("premium 100% only", {"stop_e": None, "prem": 1.0}), ("hold to 15:15", {"stop_e": None, "prem": None})):
            t = run(D, "strangle", centre, **kw)
            best[centre, lab] = (t, kw)
            show(f"centre {centre}: {lab}", t)
    print("\nSENSITIVITY (2y and 10y net / PF)")
    cases = (("base", {}), ("IV x0.9", {"sc": 0.9}), ("IV x1.1", {"sc": 1.1}), ("put skew 5% per 1% OTM", {"skew": 0.05}),
             ("put skew 10% per 1% OTM", {"skew": 0.10}), ("slip 0.5/leg", {"slip": 0.5}), ("slip 2/leg", {"slip": 2.0}),
             ("no day filter", {"filt": False}))
    for lab, extra in cases:
        print(" ", lab)
        for nm, kind, c, kw in (("straddle live", "straddle", "open", {}),
                                ("strangle open live exits", "strangle", "open", {}),
                                ("strangle open range only", "strangle", "open", {"prem": None}),
                                ("strangle spot live exits", "strangle", "spot", {}),
                                ("strangle spot range only", "strangle", "spot", {"prem": None})):
            t = run(D, kind, c, **{**kw, **extra})
            print(f"    {nm:26s} 10y {st(t)}\n    {'':26s}  2y {st(t[t.day >= '2024-12-17'])}")
    print("\nBY YEAR net Rs")
    cols = {"straddle": live}
    for c in ("open", "spot"):
        for lab in ("live exits: range + 25%", "range only"):
            cols[f"{c}/{lab[:10]}"] = best[c, lab][0]
    print(pd.DataFrame({k: t.groupby(t.day.dt.year).rs.sum() for k, t in cols.items()}).round().to_string())
    for k, t in cols.items():
        print(f"{k:18s} exits {t.why.value_counts().to_dict()} expiry: {st(t[t.exp])} | other: {st(t[~t.exp])}")
    print("\nDECEMBER 2026")
    for k, t in cols.items():
        print(k)
        print(t[t.day >= "2026-12-01"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

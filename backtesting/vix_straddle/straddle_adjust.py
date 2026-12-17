"""Adjustment rules for the live 10:00 NIFTY VIX straddle. MODELLED options (Black-Scholes, IV = VIX).

Base = the live rules: ATM at 10:00, exit on NIFTY outside the 09:15 open +/- E, combined premium +25%, 15:15.
An adjustment is decided on a 5m close, at most `n` times a day, not after 14:45. With adjustments the +25%
premium stop becomes "day loss >= 25% of the entry premium", which is the same thing until the first one.

Triggers  ratio r   dearer leg >= r x cheaper leg
          delta d   |net delta| of the open legs >= d (per option, so 1 lot of futures = 1.0)
          move x    |NIFTY - the straddle's strike| >= x * E
          leg m     a leg >= m x its own entry price
Actions   out       losing leg bought back, sold again further away where its price matches the other leg
          out100    losing leg moved 100 points further away
          in        winning leg bought back, sold again closer, where its price matches the losing leg
          recentre  both legs bought back, new ATM straddle sold
          cut       losing leg bought back, the winning leg kept alone
          wing      an option 200 points beyond the losing leg's strike bought as protection
          exit      everything closed
Range stop "keep" = live range stay; "off" = the adjustment replaces it (day-loss stop and 15:15 remain).

Rules are ranked on 2016-10..2022-12 only; 2023-01..2026-12 is the check.
Run: uv run python backtesting/vix_straddle/straddle_adjust.py
"""

import itertools
import sys
from datetime import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import strangle_vs_straddle as SV
from scipy.special import ndtr

LOT, STEP, J = 65, 50, 24                # strike grid: K0 +/- J * 50
LAST_ADJ = time(14, 45)
SPLIT = pd.Timestamp("2023-01-01")


def grid(D, sc=1.0, skew=0.0):
    """Per-day price and delta tables on the strike grid, one row per 5m close."""
    out = []
    for q in D:
        if not (q["filt"] and q["inside"] and q["nva"]):
            continue
        k0 = round(q["spot"] / STEP) * STEP
        ks = k0 + STEP * np.arange(-J, J + 1)
        iv = q["iv"][:, None] * sc * (1 + skew * (q["spot"] - ks) / q["spot"] * 100)
        s, t = q["C"][:, None], q["t"][:, None]
        c, p = SV.bs(s, ks, t, iv, True), SV.bs(s, ks, t, iv, False)
        d1 = (np.log(s / ks) + (SV.R + iv * iv / 2) * t) / (iv * np.sqrt(t))
        dc = ndtr(d1)
        out.append(dict(q=q, ks=ks, c=c.tolist(), p=p.tolist(), dc=dc.tolist(), sc=sc, skew=skew,
                        S=q["C"].tolist(), H=q["H"].tolist(), L=q["L"].tolist(), O=q["O"].tolist(),
                        late=[x.time() > LAST_ADJ for x in q["ct"]],
                        stt=0.0015 if q["day"] >= pd.Timestamp("2026-04-01") else 0.001))
    return out


def nearest(row, idx, target):
    return min(idx, key=lambda j: abs(row[j] - target)) if len(idx) else None


def day(g, trig=None, lvl=0.0, act=None, n=0, rng=True, slip=1.0):
    """(net Rs, adjustments made, exit reason) for one day."""
    q, C, P, S = g["q"], g["c"], g["p"], g["S"]
    e, hi, lo = q["e"], q["o"] + q["e"], q["o"] - q["e"]
    legs = {"c": [J, C[0][J]], "p": [J, P[0][J]]}        # short legs: [strike index, price sold at]
    wings = []                                           # bought: [side, index]
    cash = C[0][J] + P[0][J]                             # mid premium received less paid
    sold, bought, orders = cash, 0.0, 2
    stop, done, why = 0.25 * cash, 0, "time"
    last = len(S) - 1
    tab = {"c": C, "p": P}

    def value(i):
        return sum(tab[k][i][v[0]] for k, v in legs.items()) - sum(tab[k][i][j] for k, j in wings)

    end = None
    for i in range(1, last + 1):
        if rng and (g["H"][i] >= hi or g["L"][i] <= lo):
            s = max(g["O"][i], hi) if g["H"][i] >= hi else min(g["O"][i], lo)
            f = lambda k, j: float(SV.bs(s, g["ks"][j], q["tm"][i], q["iv"][i] * g["sc"] * (  # noqa: B023, E731
                1 + g["skew"] * (q["spot"] - g["ks"][j]) / q["spot"] * 100), k == "c"))      # noqa: B023
            end, why = ([f(k, v[0]) for k, v in legs.items()], [f(k, j) for k, j in wings]), "range"
            break
        if value(i) - cash >= stop:
            why = "loss"
            break
        if i == last:
            break
        if not trig or done >= n or len(legs) < 2 or g["late"][i]:
            continue
        a, b = C[i][legs["c"][0]], P[i][legs["p"][0]]
        lose, win = ("c", "p") if a >= b else ("p", "c")
        if trig == "ratio":
            hit = max(a, b) >= lvl * max(min(a, b), 0.05)
        elif trig == "delta":
            net = g["dc"][i][legs["c"][0]] + g["dc"][i][legs["p"][0]] - 1
            hit = abs(net) >= lvl
            lose, win = ("c", "p") if net > 0 else ("p", "c")
        elif trig == "move":
            mid = (g["ks"][legs["c"][0]] + g["ks"][legs["p"][0]]) / 2
            hit = abs(S[i] - mid) >= lvl * e
            lose, win = ("c", "p") if S[i] > mid else ("p", "c")
        else:
            m = {k: tab[k][i][v[0]] / max(v[1], 0.05) for k, v in legs.items()}
            lose = max(m, key=m.get)
            win = "p" if lose == "c" else "c"
            hit = m[lose] >= lvl
        if not hit:
            continue
        if act == "exit":
            why = "adj exit"
            break
        jl, jw = legs[lose][0], legs[win][0]
        up = 1 if lose == "c" else -1
        moves = []                                        # (side, new index or None)
        if act in ("out", "out100"):
            far = range(jl + 1, 2 * J + 1) if up > 0 else range(0, jl)
            j = nearest(tab[lose][i], far, tab[win][i][jw]) if act == "out" else jl + 2 * up
            if j is None or not 0 <= j <= 2 * J:
                continue
            moves = [(lose, j)]
        elif act == "in":
            near = range(jw + 1, 2 * J + 1) if up > 0 else range(0, jw)
            j = nearest(tab[win][i], near, tab[lose][i][jl])
            if j is None:
                continue
            moves = [(win, j)]
        elif act == "recentre":
            j = int(round((S[i] - g["ks"][0]) / STEP))
            if not 0 <= j <= 2 * J or (j == jl and j == jw):
                continue
            moves = [(k, j) for k in ("c", "p") if legs[k][0] != j]
        elif act == "cut":
            moves = [(lose, None)]
        elif act == "wing":
            j = jl + 4 * up
            if not 0 <= j <= 2 * J or wings:
                continue
            wings.append((lose, j))
            x = tab[lose][i][j]
            cash, bought, orders, done = cash - x, bought + x, orders + 1, done + 1
            continue
        for k, j in moves:
            x = tab[k][i][legs[k][0]]
            cash, bought, orders = cash - x, bought + x, orders + 1
            if j is None:
                del legs[k]
            else:
                y = tab[k][i][j]
                legs[k] = [j, y]
                cash, sold, orders = cash + y, sold + y, orders + 1
        done += 1
    if end is None:
        end = [tab[k][i][v[0]] for k, v in legs.items()], [tab[k][i][j] for k, j in wings]
    cash += sum(end[1]) - sum(end[0])
    sold, bought, orders = sold + sum(end[1]), bought + sum(end[0]), orders + len(end[0]) + len(end[1])
    rs = (cash - orders * slip) * LOT - 20 * orders - g["stt"] * (sold - slip * orders / 2) * LOT - 0.00035 * (sold + bought) * LOT
    return rs, done, why


def run(G, slip=1.0, **kw):
    r = [day(g, slip=slip, **kw) for g in G]
    return pd.DataFrame(r, columns=["rs", "adj", "why"], index=[g["q"]["day"] for g in G])


def st(r):
    eq = r.cumsum()
    dd = min((eq - eq.cummax().clip(lower=0)).min(), 0)
    loss = -r[r < 0].sum()
    return dict(net=round(r.sum()), PF=round(r[r > 0].sum() / loss, 2) if loss else np.inf, win=round(100 * (r > 0).mean(), 1),
                DD=round(dd), worst=round(r.min()))


def tstat(d):
    return round(d.mean() / d.std() * len(d) ** 0.5, 2) if d.std() else 0.0


def main():
    D = SV.prepare()
    G = grid(D)
    base = run(G)
    old = SV.run(D, "straddle")
    assert len(old) == len(base) and abs(old.rs.sum() - base.rs.sum()) < 5, (old.rs.sum(), base.rs.sum())
    a = base.index < SPLIT
    print(f"base equals the live-rule backtest: {len(base)} days, net {base.rs.sum():,.0f}")
    print("base train", st(base.rs[a]), "\nbase check", st(base.rs[~a]))
    b_off = run(G, rng=False)
    print("no range stop, no adjustment: train", st(b_off.rs[a]), "check", st(b_off.rs[~a]))

    levels = {"ratio": (1.5, 2.0, 2.5, 3.0, 4.0), "delta": (0.2, 0.3, 0.4, 0.5, 0.6),
              "move": (0.2, 0.3, 0.4, 0.5, 0.6, 0.75), "leg": (1.25, 1.5, 1.75, 2.0)}
    rows, keep = [], {}
    for trig, act in itertools.product(levels, ("out", "out100", "in", "recentre", "cut", "wing", "exit")):
        for lvl, n, rng in itertools.product(levels[trig], (1, 3) if act in ("out", "out100", "in", "recentre") else (1,),
                                             (True, False)):
            t = run(G, trig=trig, lvl=lvl, act=act, n=n, rng=rng)
            key = (trig, lvl, act, n, "keep" if rng else "off")
            keep[key] = t
            tr, te = st(t.rs[a]), st(t.rs[~a])
            rows.append((*key, round(100 * (t.adj > 0).mean()), tr["net"], tr["PF"], tr["DD"], tstat((t.rs - base.rs)[a]),
                         te["net"], te["PF"], te["DD"], te["worst"], tstat((t.rs - base.rs)[~a])))
    R = pd.DataFrame(rows, columns="trig lvl act n range adj% tr_net tr_PF tr_DD tr_t ck_net ck_PF ck_DD ck_worst ck_t".split())
    R.to_csv(Path(__file__).with_name("straddle_adjust_results.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(f"\n{len(R)} rules. t = daily difference from the base.")
    print("beat base net in train:", int((R.tr_net > st(base.rs[a])["net"]).sum()), " in check:",
          int((R.ck_net > st(base.rs[~a])["net"]).sum()), " in both:",
          int(((R.tr_net > st(base.rs[a])["net"]) & (R.ck_net > st(base.rs[~a])["net"])).sum()))
    print("\nTOP 20 by train net\n", R.sort_values("tr_net", ascending=False).head(20).to_string(index=False))
    print("\nTOP 12 by train PF\n", R.sort_values("tr_PF", ascending=False).head(12).to_string(index=False))
    print("\nBEST OF EACH TRIGGER x ACTION by train net\n",
          R.sort_values("tr_net", ascending=False).groupby(["trig", "act"]).head(1).sort_values(["act", "trig"]).to_string(index=False))
    print("\nUSER RULE (ratio -> losing leg further away)\n",
          R[(R.trig == "ratio") & R.act.isin(["out", "out100"])].to_string(index=False))


if __name__ == "__main__":
    main()

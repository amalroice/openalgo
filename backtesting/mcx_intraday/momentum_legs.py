"""Find more momentum legs (follow a big move) and build a book chosen on 2016-2023 only.

Families (all intraday, flat by the close, same fills and costs as ideas.py):
  MOM  at anchor time t (every 30 min 11:00-22:30 IST, plus London open, US exchange open and
       US stock open, DST-aware): if close(t-) - day open >= k x ATR, go with it.
  GAPF 09:00 gap vs previous close >= k x ATR: follow it after d minutes.

Selection, 2016-2023 only: train win >= 60, PF >= 1.3, >= 60 trades, and both k neighbours
(one step smaller and larger, same other settings) train PF >= 1.1. Then greedy by train
score: a leg is added if fewer than 30% of its trade days are shared with legs already taken
on the same commodity. 2024-2026 is looked at only after the book is fixed.

Run:  uv run python backtesting/mcx_intraday/momentum_legs.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ideas as I  # noqa: E402

NAMES = ("NATURALGAS", "CRUDEOIL", "SILVER", "GOLD")
KS = (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
GKS = (0.2, 0.3, 0.4, 0.5, 0.6)


def anchor_times(D):
    A = {f"{m // 60:02d}{m % 60:02d}": np.full(D["n"], m) for m in range(660, 1351, 30)}
    for k, v in I.anchors(D).items():
        if k in ("LON", "USX", "US930"):
            A[k] = v
    return A


def mom(D):
    o0, a = D["o"][D["ds"]], D["atr"]
    for an, t_min in anchor_times(D).items():
        t = I.at(D, t_min)
        base = np.flatnonzero((t > D["ds"]) & ~np.isnan(a))
        e0 = t[base]
        mv0 = D["c"][e0 - 1] - o0[base]
        last0 = D["de"][base] - 1
        xh = {h: I.at(D, t_min + h)[base] for h in (60, 120, 240)}
        for k, s, tg, hold in itertools.product(KS, (0.3, 0.5, 0.8), ("R0.5", "R1", "none"),
                                                (60, 120, 240, "close")):
            ok = np.abs(mv0) >= k * a[base]
            if hold == "close":
                x = last0
            else:
                x = np.minimum(np.where(xh[hold] > 0, xh[hold] - 1, last0), last0)
            ok &= x >= e0
            days = base[ok]
            tt = ("R", 0.0) if tg == "none" else ("R", float(tg[1:]))
            yield ("MOM", an, s, tg, hold), k, days, e0[ok], np.sign(mv0[ok]), s * a[days], tt, x[ok]


def gapf(D):
    ds, a = D["ds"], D["atr"]
    gap = D["o"][ds] - D["pc"]
    first = D["mod"][ds]
    for dly, s, tg, ex in itertools.product((5, 15, 30), (0.3, 0.5, 0.8), ("R0.5", "R1", "none"),
                                            (780, 1020, "close")):
        e = I.at(D, first + dly)
        x_all = I.exit_idx(D, np.arange(D["n"]), ex)
        for k in GKS:
            ok = (np.abs(gap) >= k * a) & (e >= 0) & ~np.isnan(a) & (x_all >= e)
            days = np.flatnonzero(ok)
            tt = ("R", 0.0) if tg == "none" else ("R", float(tg[1:]))
            yield ("GAPF", f"d{dly}", s, tg, ex), k, days, e[days], np.sign(gap[days]), s * a[days], tt, x_all[days]


def pf(p):
    gl = -p[p < 0].sum()
    return p[p > 0].sum() / gl if gl > 0 else np.inf


def main() -> None:
    rows, trades = [], {}
    for name in NAMES:
        D = I.load(name)
        cost = I.S.COST + I.slip_pct(name)
        te_day = D["dates"] >= I.TEST_START
        for gen in (mom, gapf):
            for key, k, days, e, side, sd, tgt, x in gen(D):
                if len(e) < 60:
                    continue
                side = side.astype(float)
                sp, tp = I.bracket(D, e, side, sd, tgt)
                p = I.sim(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side, sp, np.asarray(tp, float),
                          x.astype(np.int64), cost)
                tr = ~te_day[days]
                ptr = p[tr]
                rows.append({"name": name, "key": key, "k": k, "tr_n": len(ptr),
                             "tr_win": (ptr > 0).mean() * 100 if len(ptr) else np.nan, "tr_pf": pf(ptr),
                             "score": ptr.sum()})
                if len(ptr) >= 60 and (ptr > 0).mean() >= 0.6 and pf(ptr) >= 1.3:
                    trades[(name, key, k)] = (D["dates"][days], side, p)
        sys.stdout.write(f"{name}: {len(rows)} rows, {len(trades)} train passes so far\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows)
    look = {(r.name, r.key, r.k): r.tr_pf for r in df.itertuples()}

    def robust(name, key, k):
        ks = GKS if key[0] == "GAPF" else KS
        i = ks.index(k)
        nb = [ks[j] for j in (i - 1, i + 1) if 0 <= j < len(ks)]
        return all(look.get((name, key, q), 0) >= 1.1 for q in nb)

    cand = [(c, trades[c]) for c in trades if robust(*c)]
    cand.sort(key=lambda z: -z[1][2][z[1][0] < I.TEST_START].sum())
    book, used = [], {}
    for (name, key, k), (d, side, p) in cand:
        dset = set(d.tolist())
        if any(len(dset & u) / len(dset) >= 0.3 for u in used.get(name, [])):
            continue
        used.setdefault(name, []).append(dset)
        book.append(((name, key, k), d, side, p))
    sys.stdout.write(f"\n{len(trades)} configs pass train, {len(cand)} also robust in k; book takes {len(book)} legs\n")
    fr = []
    wk_tr = len(pd.bdate_range("2016-04-01", "2023-12-31")) / 5
    wk_te = len(pd.bdate_range("2024-01-01", "2026-12-04")) / 5
    for (name, key, k), d, _side, p in book:
        lab = f"{name[:6]} {' '.join(map(str, key))} k{k}"
        f = pd.DataFrame({"date": pd.to_datetime(d), "p": p, "leg": lab})
        fr.append(f)
        a, b = f[f.date < "2024"], f[f.date >= "2024"]
        sys.stdout.write(f"  {lab:42s} train n {len(a):4d} win {(a.p > 0).mean() * 100:4.1f} PF {pf(a.p.values):4.2f} "
                         f"{len(a) / wk_tr:4.2f}/wk | test n {len(b):3d} win {(b.p > 0).mean() * 100:4.1f} "
                         f"PF {pf(b.p.values):4.2f} {len(b) / wk_te:4.2f}/wk\n")
    f = pd.concat(fr).sort_values("date")
    f.to_pickle(HERE / "out" / "momentum_book.pkl")
    for lab, q, wk in (("train 2016-23", f[f.date < "2024"], wk_tr), ("test 2024-26", f[f.date >= "2024"], wk_te),
                       ("all", f, wk_tr + wk_te)):
        sys.stdout.write(f"{lab:14s} n {len(q):4d} win {(q.p > 0).mean() * 100:4.1f}% PF {pf(q.p.values):4.2f} "
                         f"{len(q) / wk:4.2f}/wk\n")
    yr = f.groupby(f.date.dt.year).p.agg(["size", lambda s: (s > 0).mean() * 100, lambda s: pf(s.values)])
    yr.columns = ["n", "win", "pf"]
    sys.stdout.write(yr.round(2).to_string() + "\n")
    eq = f.p.cumsum()
    sys.stdout.write(f"max DD {(eq.cummax() - eq).max():.1f}% of price, total {eq.iloc[-1]:.1f}%\n")


if __name__ == "__main__":
    main()

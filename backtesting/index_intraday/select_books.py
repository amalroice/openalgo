"""Build one book per relaxed target set from index_ideas.py results, chosen on 2016-2023 only.

Target sets (thresholds applied to TRAIN only; TEST 2024-2026 is only reported):
  A  win >= 60, PF >= 1.3, aim 3+/week
  B  win >= 60, PF >= 1.5, aim ~1.5/week
  C  win >= 45, PF >= 1.5, aim 3+/week
A leg must have >= 60 train trades and both k neighbours (where the family has k) at train
PF >= 1.1. Greedy by train total: a leg joins if < 30% of its days are shared with legs
already in its market group (NIFTY+SENSEX are one group, BANKNIFTY another) and the book's
train PF stays at the set's threshold. Stops at the weekly target (train) x 1.2.

Run:  uv run python backtesting/index_intraday/select_books.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
NAMES = ("NIFTY", "BANKNIFTY", "SENSEX")
GROUP = {"NIFTY": "N", "SENSEX": "N", "BANKNIFTY": "B"}
SETS = {"A": (60, 1.3, 3.0), "B": (60, 1.5, 1.5), "C": (45, 1.5, 3.0)}
T0 = pd.Timestamp("2024-01-01")
WK_TR = len(pd.bdate_range("2016-01-01", "2023-12-31")) / 5
WK_TE = len(pd.bdate_range("2024-01-01", "2026-12-04")) / 5


def pf(p):
    p = np.asarray(p)
    gl = -p[p < 0].sum()
    return p[p > 0].sum() / gl if gl > 0 else np.inf


def stats(f):
    a, b = f[f.date < T0], f[f.date >= T0]
    return {"tr_n": len(a), "tr_win": (a.p > 0).mean() * 100, "tr_pf": pf(a.p), "tr_tpw": len(a) / WK_TR,
            "te_n": len(b), "te_win": (b.p > 0).mean() * 100, "te_pf": pf(b.p), "te_tpw": len(b) / WK_TE,
            "all_win": (f.p > 0).mean() * 100, "all_pf": pf(f.p)}


def main() -> None:
    df = pd.concat([pd.read_csv(OUT / f"{n}_ideas.csv") for n in NAMES], ignore_index=True)
    trades = {}
    for n in NAMES:
        with open(OUT / f"{n}_trades.pkl", "rb") as fh:
            for (label, k), v in pickle.load(fh).items():
                trades[(n, label, None if k is None or k != k else float(k))] = v
    look = {(r.name, r.cfg, None if pd.isna(r.k) else float(r.k)): r.tr_pf for r in df.itertuples()}
    ks = df.groupby(["name", "cfg"]).k.apply(lambda s: sorted(s.dropna().unique())).to_dict()

    def robust(n, cfg, k):
        if k is None:
            return True
        lst = ks[(n, cfg)]
        i = lst.index(k)
        return all(look.get((n, cfg, lst[j]), 0) >= 1.1 for j in (i - 1, i + 1) if 0 <= j < len(lst))

    df["family"] = df.cfg.str.split().str[0]
    sys.stdout.write("Train-pass counts and how they did in 2024-2026 (median test PF of the passers):\n")
    for s, (w, p, _) in SETS.items():
        m = (df.tr_win >= w) & (df.tr_pf >= p) & (df.tr_n >= 60)
        g = df[m].groupby(["name", "family"]).agg(n=("cfg", "size"), med_te_pf=("te_pf", "median"),
                                                 med_tr_tpw=("tr_tpw", "median"))
        sys.stdout.write(f"\nset {s}: {int(m.sum())} configs pass train\n{g.round(2).to_string()}\n")

    for s, (w, p, tpw) in SETS.items():
        m = (df.tr_win >= w) & (df.tr_pf >= p) & (df.tr_n >= 60)
        cand = [(r.name, r.cfg, None if pd.isna(r.k) else float(r.k)) for r in df[m].itertuples()]
        cand = [c for c in cand if c in trades and robust(*c)]
        cand.sort(key=lambda c: -trades[c][1][pd.to_datetime(trades[c][0]) < T0].sum())
        book, used, frames = [], {}, []
        for c in cand:
            d, pnl = trades[c]
            f = pd.DataFrame({"date": pd.to_datetime(d), "p": pnl, "leg": f"{c[0]} {c[1]} k{c[2]}"})
            ds = set(f.date)
            grp = GROUP[c[0]]
            if any(len(ds & u) / len(ds) >= 0.3 for u in used.get(grp, [])):
                continue
            trial = pd.concat([*frames, f])
            tr = trial[trial.date < T0]
            if (tr.p > 0).mean() * 100 < w or pf(tr.p) < p:
                continue
            frames.append(f)
            used.setdefault(grp, []).append(ds)
            book.append(c)
            if len(tr) / WK_TR >= tpw * 1.2:
                break
        sys.stdout.write(f"\n===== SET {s} (train win >= {w}, PF >= {p}, aim {tpw}/wk): {len(cand)} robust "
                         f"candidates, {len(book)} legs =====\n")
        if not frames:
            continue
        for f in frames:
            st = stats(f)
            sys.stdout.write(f"  {f.leg.iloc[0]:58s} tr {st['tr_n']:4d} {st['tr_win']:4.1f}% PF {st['tr_pf']:4.2f} "
                             f"{st['tr_tpw']:4.2f}/wk | te {st['te_n']:3d} {st['te_win']:4.1f}% PF {st['te_pf']:4.2f} "
                             f"{st['te_tpw']:4.2f}/wk\n")
        bk = pd.concat(frames).sort_values("date")
        st = stats(bk)
        sys.stdout.write(f"  BOOK train win {st['tr_win']:.1f}% PF {st['tr_pf']:.2f} {st['tr_tpw']:.2f}/wk | TEST win "
                         f"{st['te_win']:.1f}% PF {st['te_pf']:.2f} {st['te_tpw']:.2f}/wk | 10y PF {st['all_pf']:.2f}\n")
        yr = bk.groupby(bk.date.dt.year).p.apply(pf)
        sys.stdout.write("  yearly PF: " + " ".join(f"{y}:{v:.2f}" for y, v in yr.items()) + "\n")
        bk.to_pickle(OUT / f"book_{s}.pkl")


if __name__ == "__main__":
    main()

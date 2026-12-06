"""Smart money + momentum: the afternoon momentum signal picks the direction, an SMC pattern the entry.

Momentum signal (candidate.py): first 5m close 12:00-15:00 >= K ATR from the 09:15 open -> direction.
Entries tested AFTER that signal, in its direction only, flat by 15:15:
  BASE      market at the next open, stop STOP x ATR (the plain momentum trade, for reference)
  FVG       first same-way fair value gap formed after the signal (displacement body >= disp ATR),
            limit at its edge or middle, valid v bars, stop beyond the gap (or the base stop if wider)
  BOS       first same-way close beyond a confirmed f-bar swing after the signal, limit at a retr
            pullback of the breaking leg, stop past the leg origin
  DISC      ICT premium/discount: resting limit at a pullback to frac of the way from the signal
            close back to the 09:15 open (0.5 = equilibrium of the move), valid until 14:45,
            stop STOP x ATR beyond the limit
Fills as in search.py (limit needs a trade through; stop on the fill bar counts). Cost 0.02%.

Run: uv run python backtesting/new_indices/combo.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import search as S  # noqa: E402

K, STOP, W0, W1 = 0.5, 0.3, 720, 900
NAMES = ("NIFTYNXT50", "FINNIFTY", "MIDCPNIFTY", "NIFTY", "BANKNIFTY", "SENSEX")
CUTOFF = 885                                   # last minute (bar start) a limit may fill: 14:45


@nb.njit(cache=True)
def entry_fvg(o, h, lo, c, de, mod, atr, sig_i, sig_s, disp, mid, valid, cutoff, base_stop):
    n = len(sig_i)
    e = np.full(n, -1, np.int64)
    ent = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for d in range(n):
        if sig_i[d] < 0:
            continue
        s, a, last = sig_s[d], atr[d], de[d] - 1
        i = sig_i[d] + 2
        while i < last and mod[i] <= cutoff:
            body = abs(c[i - 1] - o[i - 1])
            ok = False
            if s > 0 and lo[i] > h[i - 2] and c[i - 1] > o[i - 1] and body >= disp * a:
                top, bot, ok = lo[i], h[i - 2], True
            elif s < 0 and h[i] < lo[i - 2] and c[i - 1] < o[i - 1] and body >= disp * a:
                top, bot, ok = lo[i - 2], h[i], True
            if not ok:
                i += 1
                continue
            lim = (top + bot) / 2 if mid else (top if s > 0 else bot)
            stp = (bot - 0.02 * a) if s > 0 else (top + 0.02 * a)
            if base_stop:
                stp = min(stp, lim - STOP_C * a) if s > 0 else max(stp, lim + STOP_C * a)
            j, filled = i + 1, -1
            while j <= min(i + valid, last - 1) and mod[j] <= cutoff:
                if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                    filled = j
                    break
                j += 1
            if filled >= 0:
                px = min(o[filled], lim) if s > 0 else max(o[filled], lim)
                if s * (px - stp) > 0:
                    e[d], ent[d], sp[d] = filled, px, stp
                break                       # one FVG attempt a day (the first after the signal)
            i = j + 1
    return e, ent, sp


@nb.njit(cache=True)
def entry_bos(o, h, lo, c, ds, de, mod, atr, sig_i, sig_s, nf, retr, valid, cutoff):
    n = len(sig_i)
    e = np.full(n, -1, np.int64)
    ent = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for d in range(n):
        if sig_i[d] < 0:
            continue
        s, a, last = sig_s[d], atr[d], de[d] - 1
        sw, swi = np.nan, -1
        i = max(sig_i[d] - 2 * nf, ds[d] + 2 * nf)
        while i < last and mod[i] <= cutoff:
            p = i - nf
            if p - nf >= ds[d]:
                ext = True
                for q in range(p - nf, p + nf + 1):
                    if q != p and ((s > 0 and h[q] >= h[p]) or (s < 0 and lo[q] <= lo[p])):
                        ext = False
                if ext:
                    sw, swi = (h[p] if s > 0 else lo[p]), p
            if i > sig_i[d] and sw == sw and s * (c[i] - sw) > 0 and s * (c[i - 1] - sw) <= 0:
                org = lo[swi] if s > 0 else h[swi]
                for q in range(swi, i + 1):
                    org = min(org, lo[q]) if s > 0 else max(org, h[q])
                tip = h[i] if s > 0 else lo[i]
                lim = tip - s * retr * abs(tip - org)
                stp = org - s * 0.02 * a
                j, filled = i + 1, -1
                while j <= min(i + valid, last - 1) and mod[j] <= cutoff:
                    if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                        filled = j
                        break
                    j += 1
                if filled >= 0:
                    px = min(o[filled], lim) if s > 0 else max(o[filled], lim)
                    if s * (px - stp) > 0:
                        e[d], ent[d], sp[d] = filled, px, stp
                    break
                sw = np.nan
                i = j
                continue
            i += 1
    return e, ent, sp


@nb.njit(cache=True)
def entry_disc(o, h, lo, c, ds, de, mod, atr, sig_i, sig_s, frac, cutoff, stop_atr):
    n = len(sig_i)
    e = np.full(n, -1, np.int64)
    ent = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for d in range(n):
        if sig_i[d] < 0:
            continue
        s, a, last = sig_s[d], atr[d], de[d] - 1
        ref = c[sig_i[d] - 1]                   # signal candle close
        lim = ref - s * frac * abs(ref - o[ds[d]])
        stp = lim - s * stop_atr * a
        for j in range(sig_i[d], last):
            if mod[j] > cutoff:
                break
            if (s > 0 and lo[j] < lim) or (s < 0 and h[j] > lim):
                px = min(o[j], lim) if s > 0 else max(o[j], lim)
                e[d], ent[d], sp[d] = j, px, stp
                break
    return e, ent, sp


STOP_C = STOP


def pf(x):
    lo = -x[x < 0].sum()
    return round(x[x > 0].sum() / lo, 2) if lo else np.inf


def evaluate(D, days, e, side, ent, sp, tg):
    sd = side * (ent - sp)
    tp = S.X.tgt_price(ent, side, sd, tg)
    p = S.sim_px(D["o"], D["h"], D["lo"], D["c"], e.astype(np.int64), side.astype(float), ent, sp,
                 np.asarray(tp, float), (D["de"][days] - 1).astype(np.int64), S.COST_PCT)
    return pd.Series(p, index=pd.to_datetime(D["dates"][days]))


def main() -> None:
    rows = []
    for name in NAMES:
        D = S.load(name)
        e0, s0 = S.T.first_cross(D["c"], D["o"], D["ds"], D["de"], D["mod"], D["atr"], K, W0, W1)
        sig_i = np.where((e0 >= 0) & (e0 < D["de"]), e0, -1).astype(np.int64)
        sig_s = s0.astype(float)
        nsig = (sig_i >= 0).sum()
        variants = {}
        # BASE: market at the next open
        days = np.flatnonzero(sig_i >= 0)
        ent = D["o"][sig_i[days]]
        variants["BASE market"] = (days, sig_i[days], sig_s[days], ent, ent - sig_s[days] * STOP * D["atr"][days])
        for disp, mid, valid, bstop in itertools.product((0.03, 0.06, 0.1), (False, True), (6, 12), (False, True)):
            e, en, st = entry_fvg(D["o"], D["h"], D["lo"], D["c"], D["de"], D["mod"], D["atr"], sig_i, sig_s,
                                  disp, mid, valid, CUTOFF, bstop)
            dd = np.flatnonzero(e >= 0)
            variants[f"FVG d{disp} {'mid' if mid else 'edge'} v{valid} {'wide' if bstop else 'gap'}stop"] = \
                (dd, e[dd], sig_s[dd], en[dd], st[dd])
        for nf, retr, valid in itertools.product((2, 3), (0.382, 0.5, 0.618), (6, 12)):
            e, en, st = entry_bos(D["o"], D["h"], D["lo"], D["c"], D["ds"], D["de"], D["mod"], D["atr"], sig_i, sig_s,
                                  nf, retr, valid, CUTOFF)
            dd = np.flatnonzero(e >= 0)
            variants[f"BOS f{nf} r{retr} v{valid}"] = (dd, e[dd], sig_s[dd], en[dd], st[dd])
        for frac, sa in itertools.product((0.25, 0.382, 0.5, 0.618), (0.2, 0.3, 0.4)):
            e, en, st = entry_disc(D["o"], D["h"], D["lo"], D["c"], D["ds"], D["de"], D["mod"], D["atr"], sig_i, sig_s,
                                   frac, CUTOFF, sa)
            dd = np.flatnonzero(e >= 0)
            variants[f"DISC f{frac} s{sa}"] = (dd, e[dd], sig_s[dd], en[dd], st[dd])
        for lab, (dd, e, sd, en, st) in variants.items():
            if len(dd) < 30:
                continue
            for tg in (("none",) if lab.startswith("BASE") else ("none", "R1", "R2", "R3")):
                p = evaluate(D, dd, e, sd, en, st, tg)
                y = p.index.year
                tr, te = p[y <= 2023], p[y >= 2024]
                rows.append({"name": name, "cfg": f"{lab} {tg}", "fam": lab.split()[0], "fill": round(len(p) / nsig, 2),
                             "tr_n": len(tr), "tr_pf": pf(tr), "te_n": len(te), "te_pf": pf(te),
                             "te_win": round((te > 0).mean() * 100, 1),
                             "te_tpw": round(len(te) / (len(pd.bdate_range("2024-01-01", "2026-12-04")) / 5), 2),
                             "avg": round(p.mean(), 3)})
        sys.stdout.write(f"{name}: {len(variants)} entry variants\n")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "out" / "combo_rows.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    base = df[df.fam == "BASE"].set_index("name")[["tr_pf", "te_pf", "te_win", "te_tpw", "avg"]]
    print("\nBASE (plain momentum, market entry):\n" + base.to_string())
    print("\nper family: median train / test PF over all variants, and share of variants beating BASE in BOTH periods")
    m = df.merge(base[["tr_pf", "te_pf"]].rename(columns={"tr_pf": "b_tr", "te_pf": "b_te"}), left_on="name",
                 right_index=True)
    m["beats"] = (m.tr_pf > m.b_tr) & (m.te_pf > m.b_te)
    print(m[m.fam != "BASE"].groupby(["fam", "name"]).agg(med_tr=("tr_pf", "median"), med_te=("te_pf", "median"),
                                                          beats=("beats", "mean"), fill=("fill", "median"),
                                                          n=("cfg", "size")).round(2).to_string())
    piv = m[m.fam != "BASE"].pivot_table(index="cfg", columns="name", values="beats", aggfunc="first")
    piv["n_beats"] = piv.sum(axis=1)
    top = piv.sort_values("n_beats", ascending=False).head(15)
    print("\nvariants beating BASE in both periods on the most indices:")
    for cfg in top.index:
        q = m[m.cfg == cfg].set_index("name")
        print(f"  {cfg:40s} beats on {int(top.loc[cfg, 'n_beats'])}/6  " +
              "  ".join(f"{n[:6]} {q.loc[n, 'tr_pf']:.2f}/{q.loc[n, 'te_pf']:.2f} ({q.loc[n, 'te_tpw']:.1f}/wk)"
                        for n in NAMES if n in q.index))


if __name__ == "__main__":
    main()

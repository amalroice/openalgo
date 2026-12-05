"""Gold swing / trend-following search on back-adjusted MCX futures (D, 4h, 1h bars, overnight holds).

Continuous series: ready/GOLD_5m.parquet kept days only. At each contract segment change the
series is ratio-adjusted so the jump from the old contract's last close to the new one's
first open is removed (position treated as rolled at that open, no roll slippage modelled).
Moves on dropped thin/tender days are therefore not counted.

Families:
  DON  Donchian N-bar breakout; exit opposite M-bar channel or ATR trail.
  EMA  EMA fast/slow cross; exit reverse cross or ATR trail.
  PB   Trend pullback: close beyond SMA T, RSI(n) stretched against the trend; exit when
       close crosses SMA5 back, after a max bar count, optional ATR stop.
  DTG  Donchian entry with fixed target R and ATR stop (higher win rate variant).
Entries and signal exits fill at the next bar open; stops/targets intrabar (gap -> open,
stop wins a tie). Cost 0.025% per round trip. P&L as percent of entry.

Run:  uv run python backtesting/gold_swing/swing.py GOLD
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
READY = REPO / "workspace/indicators/data/mcx/ready"
OUT = Path(__file__).resolve().parent / "out"
COST = 0.025  # percent per round trip
TRAIN = ("2016-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-12-31")


def continuous(name: str) -> pd.DataFrame:
    d = pd.read_parquet(READY / f"{name}_5m.parquet")
    d = d[d["keep"] & (d["seg"] >= 0)].copy()
    f, fac = 1.0, {}
    prev_last = None
    for s, g in d.groupby("seg", sort=True):
        if prev_last is not None:
            f = prev_last / g["open"].iloc[0]
        fac[s] = f
        prev_last = g["close"].iloc[-1] * f
    k = d["seg"].map(fac)
    for c in ("open", "high", "low", "close"):
        d[c] = d[c] * k
    return d


def bars(d: pd.DataFrame, tf: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if tf == "D":
        b = d.groupby(d.index.date).agg(agg)
        b.index = pd.to_datetime(b.index)
        return b
    mins = {"1h": 60, "4h": 240}[tf]
    m = (d.index.hour - 9) * 60 + d.index.minute
    key = pd.Series(pd.to_datetime(d.index.date), index=d.index) + pd.to_timedelta((m // mins) * mins + 540, "min")
    b = d.groupby(key.to_numpy()).agg(agg)
    return b


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def emaf(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def atr(h, lo, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, pc) - np.minimum(lo, pc)
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).to_numpy()


@nb.njit(cache=True)
def sim(o, h, lo, c, a, el, es, xl, xs, trail_k, stop_k, tgt_r, max_bars, cost):
    n = len(c)
    pnl = np.empty(n)
    ent = np.empty(n, np.int64)
    k = 0
    pos = 0
    i = 0
    while i < n - 1:
        if pos == 0:
            if el[i] or es[i]:
                side = 1 if el[i] else -1
                j = i + 1
                e = o[j]
                risk = stop_k * a[i] if stop_k > 0 else 0.0
                sp = e - side * risk if stop_k > 0 else np.nan
                tp = e + side * tgt_r * risk if (tgt_r > 0 and stop_k > 0) else np.nan
                tr = c[i] - side * trail_k * a[i] if trail_k > 0 else np.nan
                pos, ei, entry = side, j, e
                i = j
                # walk from the entry bar
                while True:
                    ex = np.nan
                    # stops: fixed and trail
                    lvl = np.nan
                    if not np.isnan(sp):
                        lvl = sp
                    if not np.isnan(tr):
                        if np.isnan(lvl):
                            lvl = tr
                        elif side > 0:
                            lvl = max(lvl, tr)
                        else:
                            lvl = min(lvl, tr)
                    if not np.isnan(lvl):
                        if side > 0 and lo[i] <= lvl:
                            ex = min(o[i], lvl) if i > ei else lvl
                        elif side < 0 and h[i] >= lvl:
                            ex = max(o[i], lvl) if i > ei else lvl
                    if np.isnan(ex) and not np.isnan(tp):
                        if side > 0 and h[i] >= tp:
                            ex = max(o[i], tp) if i > ei else tp
                        elif side < 0 and lo[i] <= tp:
                            ex = min(o[i], tp) if i > ei else tp
                    if np.isnan(ex) and i + 1 < n:
                        sig = xl[i] if side > 0 else xs[i]
                        if sig or (max_bars > 0 and i - ei + 1 >= max_bars):
                            ex = o[i + 1]
                            i += 1
                    if np.isnan(ex) and i == n - 1:
                        ex = c[i]
                    if not np.isnan(ex):
                        pnl[k] = side * (ex - entry) / entry * 100 - cost
                        ent[k] = ei
                        k += 1
                        pos = 0
                        break
                    if trail_k > 0:
                        nt = c[i] - side * trail_k * a[i]
                        tr = max(tr, nt) if side > 0 else min(tr, nt)
                    i += 1
                continue
        i += 1
    return pnl[:k], ent[:k]


def configs(b: pd.DataFrame):
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    a = atr(h, lo, c)
    hh = {n: pd.Series(h).rolling(n).max().shift().to_numpy() for n in (5, 10, 20, 40, 55)}
    ll = {n: pd.Series(lo).rolling(n).min().shift().to_numpy() for n in (5, 10, 20, 40, 55)}
    no = np.zeros(len(c), bool)
    for dirs in ("L", "LS"):
        sh = dirs == "LS"
        for n in (10, 20, 40, 55):
            el, es = c > hh[n], (c < ll[n]) & sh
            for m in (5, 10, 20):
                if m >= n:
                    continue
                yield f"DON n{n} exitM{m} {dirs}", (o, h, lo, c, a, el, es, c < ll[m], c > hh[m], 0.0, 0.0, 0.0, 0)
            for tk in (2.0, 3.0, 4.0):
                yield f"DON n{n} trail{tk} {dirs}", (o, h, lo, c, a, el, es, no, no, tk, 0.0, 0.0, 0)
            for sk in (1.0, 1.5, 2.0):
                for r in (0.5, 0.75, 1.0, 1.5):
                    yield f"DTG n{n} stop{sk} R{r} {dirs}", (o, h, lo, c, a, el, es, no, no, 0.0, sk, r, 0)
        for f, s in ((9, 21), (10, 30), (20, 50), (50, 200)):
            ef, es_ = emaf(c, f), emaf(c, s)
            up = (ef > es_) & (np.r_[False, ef[:-1] <= es_[:-1]])
            dn = (ef < es_) & (np.r_[False, ef[:-1] >= es_[:-1]])
            yield f"EMA {f}/{s} xcross {dirs}", (o, h, lo, c, a, up, dn & sh, dn, up, 0.0, 0.0, 0.0, 0)
            for tk in (2.0, 3.0):
                yield f"EMA {f}/{s} trail{tk} {dirs}", (o, h, lo, c, a, up, dn & sh, no, no, tk, 0.0, 0.0, 0)
        s5 = sma(c, 5)
        for t in (50, 100, 200):
            st = sma(c, t)
            for rn in (2, 3):
                r = rsi(c, rn)
                for x in (5, 10, 20, 30):
                    el = (c > st) & (r < x)
                    es = (c < st) & (r > 100 - x) & sh
                    for mb in (5, 10):
                        for sk in (0.0, 2.0, 3.0):
                            yield (f"PB sma{t} rsi{rn}<{x} max{mb} stop{sk} {dirs}",
                                   (o, h, lo, c, a, el, es, c > s5, c < s5, 0.0, sk, 0.0, mb))


def stats(p):
    if len(p) == 0:
        return 0, np.nan, np.nan
    gl = -p[p < 0].sum()
    return len(p), (p > 0).mean() * 100, (p[p > 0].sum() / gl) if gl > 0 else np.inf


def main() -> None:
    name = sys.argv[1]
    d = continuous(name)
    days = pd.Series(pd.to_datetime(sorted(set(d.index.date))))
    wk = {w: ((days >= a) & (days <= b)).sum() / 5 for w, (a, b) in (("tr", TRAIN), ("te", TEST))}
    rows = []
    for tf in ("D", "4h", "1h"):
        b = bars(d, tf)
        idx = pd.to_datetime(pd.Index(b.index).normalize())
        for label, args in configs(b):
            p, ei = sim(*args, COST)
            dt = idx[ei]
            r = {"tf": tf, "cfg": label}
            for w, (a, z) in (("tr", TRAIN), ("te", TEST)):
                m = (dt >= a) & (dt <= z)
                n, win, pf = stats(p[m])
                r.update({f"{w}_n": n, f"{w}_win": round(win, 1), f"{w}_pf": round(pf, 2),
                          f"{w}_tpw": round(n / wk[w], 2), f"{w}_ret": round(p[m].sum(), 1)})
            yrs = pd.Series(p).groupby(dt.year).sum()
            r["yrs_pos"] = f"{int((yrs > 0).sum())}/{len(yrs)}"
            r["minpf"] = min(r["tr_pf"], r["te_pf"])
            rows.append(r)
        sys.stdout.write(f"{tf}: {len(b)} bars done\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}_swing.csv", index=False)
    ok = (df.tr_win >= 60) & (df.te_win >= 60) & (df.tr_pf >= 1.6) & (df.te_pf >= 1.6)
    sys.stdout.write(f"\n{len(df)} configs; pass win>=60 & PF>=1.6 both: {int(ok.sum())}\n")
    cols = ["tf", "cfg", "tr_n", "tr_win", "tr_pf", "tr_tpw", "te_n", "te_win", "te_pf", "te_tpw", "yrs_pos"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 45):
        sys.stdout.write("\nPASS (all):\n" + df[ok].sort_values("minpf", ascending=False)[cols].head(30).to_string(index=False) + "\n")
        hw = df[(df.tr_win >= 60) & (df.te_win >= 60)]
        sys.stdout.write("\nBest min PF with win>=60 both:\n" + hw.sort_values("minpf", ascending=False)[cols].head(15).to_string(index=False) + "\n")
        sys.stdout.write("\nBest min PF any win (>= 40 trades each):\n" +
                         df[(df.tr_n >= 40) & (df.te_n >= 40)].sort_values("minpf", ascending=False)[cols].head(15).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

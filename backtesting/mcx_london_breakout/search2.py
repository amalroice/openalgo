"""Train/test search on v2 events: up to 3 filters, caps 1/2/all, 60 exits per setup.

A config PASSES only if BOTH train (2016-2023) and test (2024-2026) have
win% >= 60, PF >= 1.6 and >= 3 trades a week. Also lists the best configs by the
weaker of the two PFs (win >= 60 and >= 3/week in both), to show how close it gets.

Run:  uv run python backtesting/mcx_london_breakout/search2.py GOLD
"""

from __future__ import annotations

import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

FILTERS = ["f_trend20", "f_trend5", "f_trend50", "f_pddir", "f_isdir", "f_isloc", "f_gap",
           "f_vwap", "f_ema", "f_rsi", "f_adx", "f_vol", "f_body", "f_cloc", "f_narrow", "f_wide",
           "f_noext", "f_early", "f_extreme", "f_silver", "f_long", "f_short"]
BAD = [{"f_long", "f_short"}, {"f_narrow", "f_wide"}]
TRAIN = ("2016-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-12-31")
WIN, PF = 60.0, 1.6
TPW = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--tpw=")), 3.0))
ANYWIN = "--anywin" in sys.argv
MINREC = 1.1 if ANYWIN else 1.2


class LazyDir:
    """dict-like view over out/<NAME>_events2<TAG>/<key>.pkl, loading one setup at a time."""

    def __init__(self, d: Path):
        self.d = d
        self.files = sorted(d.glob("*.pkl"))

    def items(self):
        for p in self.files:
            k = p.stem.split("_")
            with open(p, "rb") as f:
                yield (int(k[0]), *k[1:]), pickle.load(f)

    def __getitem__(self, key):
        with open(self.d / ("_".join(map(str, key)) + ".pkl"), "rb") as f:
            return pickle.load(f)


def combos():
    for r in range(0, 4):
        for c in itertools.combinations(FILTERS, r):
            if not any(b <= set(c) for b in BAD):
                yield c


def cap_mask(m, dcode, cap):
    if cap >= 99:
        return m
    idx = np.where(m)[0]
    d = dcode[idx]
    _, first, inv = np.unique(d, return_index=True, return_inverse=True)
    rank = np.arange(len(d)) - first[inv]
    out = np.zeros_like(m)
    out[idx[rank < cap]] = True
    return out


def wstats(x, weeks):
    gp = np.clip(x, 0, None).sum(0)
    gl = -np.clip(x, None, 0).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x > 0).mean(0) * 100, gp / gl, len(x) / weeks


def main() -> None:
    name = sys.argv[1]
    tag = ("_anywin" if ANYWIN else "") + (f"_tpw{TPW:g}" if TPW != 3.0 else "")
    pk = HERE / "out" / f"{name}_events2{E.TAG}.pkl"
    if pk.exists():
        with open(pk, "rb") as f:
            res = pickle.load(f)
    else:  # per-setup files written by gen_all2.py, loaded one at a time
        res = LazyDir(HERE / "out" / f"{name}_events2{E.TAG}")
    days, _ = E.load_days(name)
    alld = pd.Series(pd.to_datetime([x["day"] for x in days]))
    wk_tr = ((alld >= TRAIN[0]) & (alld <= TRAIN[1])).sum() / 5
    wk_te = ((alld >= TEST[0]) & (alld <= TEST[1])).sum() / 5
    cl = list(combos())
    rows, tried = [], 0
    for key, (ev, out) in res.items():
        if ev.empty:
            continue
        dts = pd.to_datetime(ev["day"])
        tr = ((dts >= TRAIN[0]) & (dts <= TRAIN[1])).to_numpy()
        te = ((dts >= TEST[0]) & (dts <= TEST[1])).to_numpy()
        dcode = pd.factorize(ev["day"])[0]
        F = {f: ev[f].to_numpy(bool) for f in FILTERS}
        for c in cl:
            m0 = np.ones(len(ev), bool)
            for f in c:
                m0 &= F[f]
            if (m0 & tr).sum() < TPW * wk_tr or (m0 & te).sum() < TPW * wk_te:
                continue
            for cap in (1, 2, 99):
                m = cap_mask(m0, dcode, cap)
                if (m & tr).sum() < TPW * wk_tr or (m & te).sum() < TPW * wk_te:
                    continue
                tried += len(E.OUT_COLS)
                w1, p1, t1 = wstats(out[m & tr], wk_tr)
                w2, p2, t2 = wstats(out[m & te], wk_te)
                ok = (w1 >= WIN) & (w2 >= WIN) if not ANYWIN else np.ones(len(w1), bool)
                score = np.where(ok, np.minimum(p1, p2), -1)
                for j in np.where(score >= MINREC)[0]:
                    rows.append({"tf": key[0], "rng": key[1], "ent_end": key[2], "lvl": key[3],
                                 "entry": key[4], "filters": "+".join(c) or "-", "cap": cap,
                                 "exit": E.OUT_COLS[j], "tr_win": round(w1[j], 1), "tr_pf": round(p1[j], 2),
                                 "tr_tpw": round(t1, 2), "te_win": round(w2[j], 1), "te_pf": round(p2[j], 2),
                                 "te_tpw": round(t2, 2), "minpf": round(score[j], 2)})
        sys.stdout.write(f"{key} done, rows {len(rows)}\n")
        sys.stdout.flush()
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "out" / f"{name}_search2{E.TAG}{tag}.csv", index=False)
    npass = int((df["minpf"] >= PF).sum()) if len(df) else 0
    sys.stdout.write(f"\nconfigs evaluated (>= 3/wk both windows): {tried}; min PF >= 1.2 with win>=60 both: "
                     f"{len(df)}; PASS (PF >= 1.6 both): {npass}\n")
    if len(df):
        with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 40):
            sys.stdout.write(df.sort_values("minpf", ascending=False).head(40).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()

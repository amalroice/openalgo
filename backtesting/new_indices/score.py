"""Score search.py output: per config, how many indices pass train AND test, and the new-index details.

Pass on an index: train PF >= PF_MIN and test PF >= PF_MIN, train trades >= 50, test trades >= 25.
Run: uv run python backtesting/new_indices/score.py [PF_MIN]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
NEW = ("NIFTYNXT50", "FINNIFTY", "MIDCPNIFTY")
OLD = ("NIFTY", "BANKNIFTY", "SENSEX")


def main() -> None:
    pf_min = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
    rows = pd.concat([pd.read_csv(HERE / "out" / f"{n}_rows.csv") for n in NEW + OLD], ignore_index=True)
    rows["k"] = rows["k"].fillna(-1)
    rows["ok"] = (rows.tr_pf >= pf_min) & (rows.te_pf >= pf_min) & (rows.tr_n >= 50) & (rows.te_n >= 25)
    rows["fam"] = rows.cfg.str.split().str[0]
    tot = rows.groupby("name").ok.agg(["sum", "size"])
    print(f"configs passing train+test PF >= {pf_min} per index (chance check):\n{tot}\n")
    piv = rows.pivot_table(index=["cfg", "k"], columns="name", values="ok", aggfunc="first").fillna(False).infer_objects(copy=False)
    piv["new_pass"] = piv[list(NEW)].sum(axis=1)
    piv["old_pass"] = piv[list(OLD)].sum(axis=1)
    piv["all_pass"] = piv.new_pass + piv.old_pass
    print("configs by number of indices passing (of 6):")
    print(piv.all_pass.value_counts().sort_index(ascending=False).to_string())
    fam = piv.reset_index()
    fam["fam"] = fam.cfg.str.split().str[0]
    print("\nfamily share of configs passing >= 4 of 6:")
    print(fam[fam.all_pass >= 4].fam.value_counts().to_string())
    best = piv[piv.all_pass >= 4].sort_values(["all_pass", "new_pass"], ascending=False)
    det = rows.set_index(["cfg", "k"])
    out = []
    for key in best.index:
        r = {"cfg": key[0], "k": key[1], "pass6": int(best.loc[key, "all_pass"]), "passNEW": int(best.loc[key, "new_pass"])}
        for n in NEW + OLD:
            q = det[det.name == n]
            if key in q.index:
                x = q.loc[key]
                if isinstance(x, pd.DataFrame):
                    x = x.iloc[0]
                r[f"{n}_tr"] = round(x.tr_pf, 2)
                r[f"{n}_te"] = round(x.te_pf, 2)
                r[f"{n}_tpw"] = round(x.te_tpw, 2)
        out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(HERE / "out" / f"cross_pass_{pf_min}.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 80)
    print(f"\n{len(df)} configs pass on >= 4 of 6 indices; top 60:")
    print(df.head(60).to_string(index=False))


if __name__ == "__main__":
    main()

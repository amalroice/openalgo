"""Generate v2 events (more confirmations, fade, silver check) for all groups.

One file per setup in out/<NAME>_events2<TAG>/, so a stopped run keeps what it finished
(rerun to resume) and the parent process holds nothing. Workers: MCX_WORKERS (default 2).
Strict retest fills: MCX_STRICT=1 MCX_CLOSE_RULE=1 (see engine2).

Run:  uv run python backtesting/mcx_london_breakout/gen_all2.py GOLD
"""

from __future__ import annotations

import itertools
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import engine2 as E2  # noqa: E402

_S = {}


def _init(name):
    days, ctx = E.load_days(name)
    _S.update(days=days, ctx=E2.add_trend50(ctx, days), sil=E2.silver_map("SILVER") if name == "GOLD" else None)


def _run(key):
    ev, out = E2.gen_events2(_S["days"], _S["ctx"], _S["sil"], *key)
    return key, ev, out


def fname(key) -> str:
    return "_".join(map(str, key)) + ".pkl"


def main() -> None:
    name = sys.argv[1]
    keys = list(itertools.product(E.TFS, E.RANGE_ENDS, E.ENTRY_ENDS, E.LEVELS, E2.ENTRIES2))
    odir = HERE / "out" / f"{name}_events2{E.TAG}"
    odir.mkdir(parents=True, exist_ok=True)
    todo = [k for k in keys if not (odir / fname(k)).exists()]
    sys.stdout.write(f"{len(todo)} of {len(keys)} setups to generate (strict={E2.STRICT}, close_rule={E2.CLOSE_RULE})\n")
    with ProcessPoolExecutor(int(os.environ.get("MCX_WORKERS", "2")), initializer=_init, initargs=(name,)) as ex:
        for n, (key, ev, out) in enumerate(ex.map(_run, todo), 1):
            with open(odir / fname(key), "wb") as f:
                pickle.dump((ev, out), f)
            sys.stdout.write(f"{n}/{len(todo)} {key} {len(ev)} events\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

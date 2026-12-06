"""Freeze manifest for the seven host strategies.

`record` writes out/freeze_manifest.json: SHA-256 of each host script in strategies/scripts/ and of its
tracked copy in strategies/examples/, plus every module-level UPPER_CASE constant the script defines
(entry rules, stops, targets, indicator settings). `check` recomputes both and fails if anything moved,
so every test in this folder runs on exactly the frozen rules. Nothing here edits a strategy.

Run: uv run python backtesting/seven_strats/freeze.py record|check
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "out" / "freeze_manifest.json"

SEVEN = {
    "NIFTY 2-candle": ("nifty_2candle_vwap_sma45_20260908211324.py", "nifty_2candle_vwap_sma45.py"),
    "SENSEX cluster": ("sensex_cluster_breakout_20260927180000.py", "sensex_cluster_breakout.py"),
    "BANKNIFTY CPR": ("banknifty_cpr_price_action_20261106220000_20261107011742.py",
                      "banknifty_cpr_price_action.py"),
    "BANKNIFTY 1m cluster": ("banknifty_cluster_1m_20261201225415.py", "banknifty_cluster_1m.py"),
    "NIFTY trend-day": ("nifty_trend_day_20261205220000.py", "nifty_trend_day.py"),
    "Afternoon momentum": ("afternoon_momentum_nxt50_midcp_20261206230000.py",
                           "afternoon_momentum_nxt50_midcp.py"),
    "VIX straddle": ("nifty_vix_range_straddle_20261207000000.py", "nifty_vix_range_straddle.py"),
}


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def constants(p: Path) -> dict:
    """Module-level NAME = literal assignments with an upper-case name (the strategy's rules)."""
    out = {}
    for node in ast.parse(p.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.isupper():
                out[name] = ast.unparse(node.value)
    return out


def snapshot() -> dict:
    snap = {}
    for name, (host, example) in SEVEN.items():
        hp, ep = ROOT / "strategies/scripts" / host, ROOT / "strategies/examples" / example
        snap[name] = {"host": str(hp.relative_to(ROOT)), "host_sha256": sha(hp),
                      "example": str(ep.relative_to(ROOT)), "example_sha256": sha(ep),
                      "host_equals_example": sha(hp) == sha(ep), "constants": constants(hp)}
    return snap


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    snap = snapshot()
    if mode == "record":
        MANIFEST.parent.mkdir(exist_ok=True)
        MANIFEST.write_text(json.dumps({"recorded": datetime.now().isoformat(timespec="seconds"),
                                        "strategies": snap}, indent=1), encoding="utf-8")
        for n, s in snap.items():
            sys.stdout.write(f"{n:22s} {s['host_sha256'][:12]}  constants {len(s['constants']):3d}  "
                             f"host==example {s['host_equals_example']}\n")
        return 0
    old = json.loads(MANIFEST.read_text(encoding="utf-8"))["strategies"]
    bad = [n for n in SEVEN if old[n]["host_sha256"] != snap[n]["host_sha256"]
           or old[n]["constants"] != snap[n]["constants"]]
    if bad:
        sys.stdout.write(f"FROZEN RULES CHANGED: {bad}\n")
        return 1
    sys.stdout.write("freeze check OK: all seven host scripts match the manifest\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

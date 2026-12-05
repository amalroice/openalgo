"""Check metals_strats.bnf1m() against the LIVE 1m cluster script driven bar by bar.

backtesting/bnf_cluster_1m/replay_script.replay() runs the live script's own scan(),
atr_now(), day_position(), prior_move_pct(), open_position(), manage_bars() and
close_position() with a fake client. Here it is pointed at the live script copy in
strategies/scripts/ with the VIX gate held open (constant VIX 20), on BANKNIFTY 1m, and
compared trade for trade with bnf1m() on the same bars.

Known difference: the script fills a stop at the stop level even when a bar opens through
it; bnf1m() fills at that bar's open (more conservative). Such trades are listed apart.

Run: uv run python backtesting/mcx_metals/validate_1m.py [start] [end]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metals_strats as M  # noqa: E402

sys.path.insert(0, str(M.ROOT / "backtesting/bnf_cluster_1m"))
import replay_script as RS  # noqa: E402
import research as R  # noqa: E402

start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2025-06-01").date()
end = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-11-28").date()

S = M.silent(M.ra.load(M.ra.scripts("banknifty_cluster_1m_"), "bnf1m_live_chk"))
S.resolve_leg = lambda *_a, **_k: None
RS.S = S
b1 = R.load_1m()
b1 = b1[(pd.Index(b1.index.date) >= start - pd.Timedelta(days=10)) & (pd.Index(b1.index.date) <= end)]
vix = pd.Series(20.0, index=b1.index)
s = RS.replay(b1, vix, start, end)
s["g"] = s["net"] + S.COST_PTS

mb = b1.copy()
mb["volume"], mb["seg"], mb["fac"] = 0.0, 0, 1.0
mb["k"] = 1.0
m = M.bnf1m(mb, "IN")
m = m[pd.to_datetime(m.entry_time).dt.date >= start]
m["g"] = m["gross"]

s["k"] = pd.to_datetime(s.entry_time).dt.tz_convert(M.IST)
m["k"] = pd.to_datetime(m.entry_time).dt.tz_convert(M.IST)
j = m.merge(s, on="k", how="outer", suffixes=("_m", "_s"), indicator=True)
both = j[j._merge == "both"]
diff = both[(both.g_m - both.g_s).abs() > 0.01]
print(f"bnf1m vs live script on BANKNIFTY 1m {start}..{end}: mine {len(m)} script {len(s)} "
      f"matched {len(both)} only-mine {(j._merge == 'left_only').sum()} "
      f"only-script {(j._merge == 'right_only').sum()} different-result {len(diff)}")
print(f"gross mine {m.g.sum():.1f}  script {s.g.sum():.1f}")
if len(diff):
    # a gap-through stop: mine worse than the script's stop-level fill
    gap = diff[(diff.g_m < diff.g_s) & diff.why.eq("stop")]
    print(f"of the {len(diff)} different results, {len(gap)} are script stop fills where mine is worse "
          f"(gap-through-stop fills at the open); total effect {(diff.g_m - diff.g_s).sum():+.1f} pts")
    print(diff[["k", "dir_m", "g_m", "g_s", "why"]].head(15).to_string())
odd = j[j._merge != "both"]
if len(odd):
    print(odd[["k", "_merge", "g_m", "g_s"]].head(15).to_string())

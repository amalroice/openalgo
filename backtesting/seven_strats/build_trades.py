"""One trade list for all seven host strategies on their FROZEN rules (freeze.py check must pass).

Every engine below replays the live host script's constants / functions (no parameter is set here):
  NIFTY 2-candle        robustness/engines.nifty()            lot 65, cost 3 pts, exits at bar close
  BANKNIFTY CPR         robustness/engines.bnf() + VIX band    lot 30, cost 5 pts
  SENSEX cluster        futures_underlying/compare.run_sensex  lot 20, cost 10 pts, 0.6% rule
  BANKNIFTY 1m cluster  mcx_metals/metals_strats.bnf1m         lot 30, cost 10 pts, stop fills at the
                        (fill="open": a bar opening through the stop fills at its open, the honest fill)
  NIFTY trend-day       futures_underlying/compare.run_trend   lot 65, cost 3 pts, PLAIN book
  Afternoon momentum    new_indices/monthwise.trades           NXT50 lot 25 + MIDCP lot 120, cost 0.02%
  VIX straddle          vix_straddle/straddle_bt.run + day filter (Black-Scholes premiums at IV = VIX,
                        trading-time clock, Rs 80 brokerage + STT + 1 pt/leg slippage)

Rs = index points x lot after the point cost (1 lot each, as live). The straddle is in modelled premium Rs.

Outputs out/trades_is.pkl (each strategy's full history to 2026-12-04) and out/trades_oos.pkl
(history the strategy never saw: BANKNIFTY 1m 2017-01..2020-09, trend-day 2015).

Run: uv run python backtesting/seven_strats/build_trades.py [is|oos|all|afternoon]
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parent
ROOT = BT.parent
for p in ("robustness", "futures_underlying", "new_indices", "mcx_metals", "bnf_cluster_1m", "vix_straddle"):
    sys.path.insert(0, str(BT / p))
END = date(2026, 12, 4)
IST = "Asia/Kolkata"


def naive(s) -> pd.Series:
    s = pd.to_datetime(pd.Series(s))
    if s.dt.tz is not None:
        s = s.dt.tz_convert(IST).dt.tz_localize(None)
    return s.reset_index(drop=True)


def frame(name, t_in, t_out, rs, direction, extra=None) -> pd.DataFrame:
    d = pd.DataFrame({"strategy": name, "t_in": naive(t_in), "t_out": naive(t_out),
                      "rs": np.asarray(rs, float), "dir": np.asarray(direction)})
    for k, v in (extra or {}).items():
        d[k] = np.asarray(v)
    d["date"] = d.t_in.dt.normalize()
    return d[d.date.dt.date <= END]


# ----------------------------------------------------------------------------- engines
def nifty():
    import engines as E
    t = E.nifty(start=date(2016, 1, 1), end=END)
    return frame("NIFTY 2-candle", t.entry_time, t.exit_time, t.net * 65, t.dir, {"pts": t.net})


def bnf_cpr():
    import engines as E
    m = E.bnf_module()
    t = E.bnf(start=date(2016, 1, 1), end=END)
    t = t[(t.vix >= m.VIX_MIN) & (t.vix <= m.VIX_MAX)]
    return frame("BANKNIFTY CPR", t.entry_time, t.exit_time, t.net * 30, t.dir, {"pts": t.net})


def sensex():
    import compare as C
    C.FIRST = date(2016, 1, 1)
    t = C.run_sensex(C.spot_bars("SENSEX"), C.vix_series())
    return frame("SENSEX cluster", t.t_in, t.t_out, t.pts * 20, t.dir, {"pts": t.pts})


def trend(bars=None, first=date(2016, 1, 1)):
    import compare as C
    C.FIRST = first
    t = C.run_trend(C.spot_bars("NIFTY") if bars is None else bars, C.vix_series())
    return frame("NIFTY trend-day", t.t_in, t.t_out, t.pts * 65, t.dir, {"pts": t.pts})


def afternoon():
    import monthwise as MW
    parts = []
    for n in ("NIFTYNXT50", "MIDCPNIFTY"):
        t = MW.trades(n)
        parts.append(frame("Afternoon momentum", t.t_in, t.t_out, t.pts_rs,
                           np.where(t.side > 0, "long", "short"),
                           {"pts": t.pts, "leg": n, "opt_1": t.opt_1, "opt_3": t.opt_3}))
    return pd.concat(parts, ignore_index=True)


def _bnf1m_engine():
    """metals_strats.bnf1m, unchanged except each row also records the bar it closed on."""
    import metals_strats as M
    src = inspect.getsource(M.bnf1m).replace("def bnf1m(", "def bnf1m_x(")
    src = src.replace("rows.append(_r1(pos, ", "rows.append(_rx(pos, g.index[min(i, n - 1)], ")

    def _rx(pos, t_out, gross):
        r = M._r1(pos, gross)
        r["t_out"] = t_out + pd.Timedelta(minutes=1)
        return r
    ns = dict(vars(M))
    ns["_rx"] = _rx
    exec(compile(src, "bnf1m_x", "exec"), ns)  # noqa: S102
    return ns["bnf1m_x"]


def bnf1m(b1=None):
    import research as R
    if b1 is None:
        b1 = R.load_1m()
    b1 = b1.copy()
    b1["volume"], b1["seg"], b1["fac"], b1["k"] = 0.0, 0, 1.0, 1.0
    v = pd.read_parquet(R.VIX).sort_index()
    v = v[~v.index.duplicated(keep="last")].close
    v.index = v.index + pd.Timedelta(minutes=5)  # a 5m VIX bar is known at its end
    t = _bnf1m_engine()(b1, "IN", vix=v, fill="open")
    net = t.gross - 10.0
    return frame("BANKNIFTY 1m cluster", t.entry_time, t.t_out, net * 30, t.dir, {"pts": net})


def straddle(start="2016-10-01"):
    sys.argv = [sys.argv[0], start, str(END), "trading"]
    import straddle_bt as S
    S.CLOCK = "trading"
    src = inspect.getsource(S.run).replace('"rs": rs})', '"rs": rs, "t_out": t_out, "t_in": t_in})')
    ns = dict(vars(S))
    exec(compile(src, "straddle_run_x", "exec"), ns)  # noqa: S102
    bars = S.C.spot_bars("NIFTY")
    vix = S.C.vix_series()
    vix = vix[(vix > 5) & (vix < 100)]
    vixn = vix.copy()
    vixn.index = vixn.index.tz_convert(IST).tz_localize(None)

    class V:
        @staticmethod
        def asof(t):
            t = pd.Timestamp(t)
            return vixn.asof(t.tz_localize(None) if t.tz is not None else t)

    S.TRADING.update(set(bars.index.date))
    sel = bars[(bars.index.tz_localize(None) >= pd.Timestamp(start))
               & (bars.index.tz_localize(None) < pd.Timestamp(END) + pd.Timedelta(days=1))]
    days = list(sel.groupby(sel.index.date))
    t = ns["run"](days, V, S.TRADING, m=1.0, prem=0.25)
    # day filter of the host script: skip if yesterday's high-low > 1.6 E or the 09:15 candle > 0.4 E
    live = _load_script("nifty_vix_range_straddle_")
    flags = []
    prev_rng = None
    for d, g in sel.groupby(sel.index.date):
        o = float(g.open.iloc[0])
        v0 = V.asof(g.index[0])
        e = o * v0 / 100 / np.sqrt(252) if v0 == v0 else np.nan
        bar1 = float(g.high.iloc[0] - g.low.iloc[0])
        why = live.skip_reason(prev_rng, bar1, e) if (prev_rng is not None and e == e) else None
        flags.append({"day": pd.Timestamp(d), "skip": why is not None})
        prev_rng = float(g.high.max() - g.low.min())
    f = pd.DataFrame(flags).set_index("day").skip
    t = t[~t.day.map(f).fillna(False).astype(bool)]
    return frame("VIX straddle", t.t_in, t.t_out, t.rs, np.full(len(t), "short vol"),
                 {"why": t.why, "vix": t.vix})


def _load_script(prefix):
    import run_all as ra
    m = ra.load(ra.scripts(prefix), prefix + "frozen")
    m.log = lambda *_a, **_k: None
    return m


# ----------------------------------------------------------------------------- main
def build_is() -> pd.DataFrame:
    parts = []
    for fn in (nifty, sensex, bnf_cpr, bnf1m, trend, afternoon, straddle):
        sys.stdout.write(f"building {fn.__name__} ...\n")
        sys.stdout.flush()
        t = fn()
        sys.stdout.write(f"  {t.strategy.iloc[0]}: {len(t)} trades {t.date.min().date()} .. "
                         f"{t.date.max().date()}  Rs {t.rs.sum():,.0f}\n")
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    df.to_pickle(HERE / "out" / "trades_is.pkl")
    return df


def build_oos() -> pd.DataFrame:
    import compare as C
    parts = []
    # trend-day: NIFTY 5m 2015 (+ the first weeks of 2016 so a trade's ATR history is continuous)
    old = pd.read_parquet(HERE / "data" / "NIFTY_5m_2015.parquet")
    old.index = pd.to_datetime(old.index).tz_convert(C.IST)
    old = old[(old.index.dayofweek < 5)]
    m = old.index.hour * 60 + old.index.minute
    old = old[(m >= 555) & (m <= 925)][["open", "high", "low", "close"]]
    t = trend(old, first=date(2015, 1, 1))
    parts.append(t[t.date < "2016-01-01"])
    # BANKNIFTY 1m: 2017-01..2020-09 (VIX history starts 2016-01, so the VIX > 13 gate is real)
    b = pd.read_parquet(HERE / "data" / "BANKNIFTY_1m_2017_2020.parquet").sort_index()
    b.index = pd.to_datetime(b.index).tz_convert(IST)
    b = b[~b.index.duplicated(keep="last")]
    b = b[b.index.dayofweek < 5]
    m = b.index.hour * 60 + b.index.minute
    b = b[(m >= 555) & (m <= 929)][["open", "high", "low", "close"]]
    n = b.groupby(b.index.date).size()
    b = b[pd.Index(b.index.date).isin(set(n[n >= 300].index))]
    parts.append(bnf1m(b))
    df = pd.concat(parts, ignore_index=True)
    df.to_pickle(HERE / "out" / "trades_oos.pkl")
    for s, g in df.groupby("strategy"):
        sys.stdout.write(f"OOS {s}: {len(g)} trades {g.date.min().date()} .. {g.date.max().date()}\n")
    return df


def main() -> int:
    chk = subprocess.run([sys.executable, str(HERE / "freeze.py"), "check"], capture_output=True, text=True)
    sys.stdout.write(chk.stdout)
    if chk.returncode:
        return 1
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("is", "all"):
        build_is()
    if what in ("oos", "all"):
        build_oos()
    if what == "afternoon":  # refresh only the afternoon rows (adds the option-model columns)
        t = pd.read_pickle(HERE / "out" / "trades_is.pkl")
        t = pd.concat([t[t.strategy != "Afternoon momentum"], afternoon()], ignore_index=True)
        t.to_pickle(HERE / "out" / "trades_is.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

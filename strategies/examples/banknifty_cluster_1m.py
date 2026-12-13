"""BANKNIFTY range-cluster breakout, 1-minute candles. PAPER ONLY (from 2026-12-02).

Built 2026-12-01 at the user's request: the SENSEX cluster breakout idea on
BANKNIFTY 1m bars, tuned for a win rate above 50% and at least 3 trades a
week. No order is ever sent: every entry and exit is logged with the index
price and, for reference, the premium of the 200-pt ITM monthly option
(CE for a long, PE for a short) the trade would have used.

Rule (long; short is the mirror):
    1. Cluster: at least MIN_CANDLES consecutive completed 1m candles inside one
       box whose height (highest high - lowest low) is at most BOX_PCT (0.12%)
       of price. The box height is checked on every bar; when a candle does not
       fit, the oldest candles drop off until the rest fit.
    2. Signal: the first candle that CLOSES above the box (short: below it).
    3. Gates at the signal bar, all required:
         India VIX above VIX_MIN (13) and at or below VIX_MAX (no cap from 2026-12-04; 16 from 2026-12-02)
         signal bar range >= MIN_BAR_ATR (1.5) x ATR(14, 1m)
         close in the trade-side part of today's range so far >= MIN_DAY_POSITION (0.5)
         box height between MIN_BOX_ATR (1.08) and MAX_BOX_ATR (2.0) x ATR
         entry (the next bar) between NO_NEW_ENTRY_BEFORE 09:30 and NO_NEW_ENTRY_AFTER 12:30
         at most MAX_TRADES_PER_DAY (2), one position at a time
         bank breadth with the trade (from 2026-12-14): of the 14 BANKNIFTY
         banks, advancers >= BREADTH_MIN (1.5) x decliners for a long
         (decliners >= 1.5 x advancers for a short), each bank's LTP vs its
         previous close; fewer than BREADTH_MIN_STOCKS (12) readable -> skip
    4. Entry: the index price as the signal candle completes (the backtest uses
       the next bar's open). R = entry to the box edge, capped at
       MAX_INITIAL_RISK_ATR (2.5) x ATR.
    5. Exits, checked bar by bar in this order (as the backtest does):
         stop        initial stop STOP_R (2.0) x R from entry; also polled
                     every STOP_POLL_SECONDS on the index between bars
         lock        once the best move reaches LOCK_AT_R (0.75) x R, the stop is
                     never worse than entry + LOCK_TO_R (0.25) x R; no target,
                     a locked trade rides to the stop or the square-off
         tighten     at bar TIGHTEN_BARS (20) after entry, if not locked, the
                     stop moves to entry - TIGHTEN_R (1.0) x R
         time stop   at bar TIME_STOP_BARS (15), if the best move is still under
                     TIME_STOP_R (0.1) x R, exit at that bar's close
         square-off  SQUARE_OFF 15:00
       After an exit a new cluster may only start on the bar after the exit bar.

Backtest, BANKNIFTY 1m 2020-10..2026-11, stops filled AT the level, 10 index
points a trade cost (backtesting/bnf_cluster_1m/: research_loss.py,
compare_pf.py, skip_wide_sl.py):

                      trades/wk  win%  avg win  avg loss   PF   net pts
    2020-10..2026-11     3.98    60.1    +67.4    -79.5   1.28  +10,226
    2020-23 (chosen)                                       1.15
    2024-26 (checked)                                      1.41
    2026 (Jan-Nov)       3.1     65.3    +72.5   -118.2   1.16     +954

    Losing months: 23 of 62. Worst month about -1,150 pts (about Rs -34,500 a
    lot of 30). The edge is thin: at 15 pts a trade it is about breakeven,
    so the fills logged here (index slippage at stops, option premiums) are
    what decide whether it is worth trading.

Note on logging: the strategy host captures stdout to log/strategies/, so
print() is the logging channel here. That is the host contract and differs
deliberately from the repo-wide rule that application modules use utils.logging.

Tracked twin: strategies/examples/banknifty_cluster_1m.py.
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from datetime import datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from openalgo import api

# =============================================================================
# CONFIGURATION  (per-strategy env vars do not exist in the host - edit here)
# =============================================================================

STRATEGY_TAG = "BANKNIFTY_CLUSTER_1M"
UNDERLYING = "BANKNIFTY"
INDEX_EXCHANGE = "NSE_INDEX"
FO_EXCHANGE = "NFO"
INTERVAL = "1m"

MIN_CANDLES = 4                     # cluster length before a breakout counts
BOX_PCT = 0.0012                    # box height as a fraction of price (0.12%)
VIX_MIN = 13.0                      # India VIX must be above this
VIX_MAX = float("inf")              # no upper cap from 2026-12-04 (user; 1y test: VIX>13 + 0.6 rule PF 1.23 vs 1.05 with the 16 cap); was 16.0 from 2026-12-02
MIN_BAR_ATR = 1.5                   # signal bar range >= this x ATR
MIN_DAY_POSITION = 0.5              # close in the trade-side part of today's range
MAX_PRIOR_MOVE_PCT = 0.6            # skip if BANKNIFTY already ran this % its way today (short: from the
                                    # day high, long: from the day low); user 2026-12-04, None = off
# Bank breadth gate, added 2026-12-14 at the user's request (paper). Backtest, 1 lot,
# 10 pts cost: 2023-26 PF 1.46 -> 2.20, win 62.5% -> 71.1%, 291 -> 128 trades, every
# year PF >= 1.88; BUT 2021-22 (never tuned on) PF 0.91 -> 0.72 - judge it on paper.
# Heavyweight-only versions (top 5, HDFC+ICICI, index-weighted) were all worse.
# None = off.
BREADTH_MIN = 1.5
BREADTH_MIN_STOCKS = 12             # skip the signal if fewer bank quotes are readable
BREADTH_BANKS = [
    "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA",
    "PNB", "CANBK", "FEDERALBNK", "IDFCFIRSTB", "AUBANK", "UNIONBANK", "YESBANK",
]
MIN_BOX_ATR = 1.08                  # box height >= this x ATR (thin boxes were noise)
MAX_BOX_ATR = 2.0                   # box height <= this x ATR
MAX_INITIAL_RISK_ATR = 2.5          # R = entry to box edge, capped at this x ATR
STOP_R = 2.0                        # initial stop, in R
LOCK_AT_R = 0.75                    # best move that arms the lock, in R
LOCK_TO_R = 0.25                    # the lock's floor, in R of profit
TIME_STOP_BARS = 15                 # bar after entry that checks progress
TIME_STOP_R = 0.1                   # exit then if the best move is under this, in R
TIGHTEN_BARS = 20                   # bar after entry that tightens an unlocked stop
TIGHTEN_R = 1.0                     # ... to this many R from entry
MAX_TRADES_PER_DAY = 2
COST_PTS = 10.0                     # assumed round-trip cost in index points (backtest)
ITM_POINTS = 200                    # reference option: this far in the money, monthly
ATR_PERIOD = 14
ATR_WARMUP_DAYS = 5                 # calendar days of prior 1m bars for the ATR

SESSION_OPEN = dtime(9, 15)
NO_NEW_ENTRY_BEFORE = dtime(9, 30)
NO_NEW_ENTRY_AFTER = dtime(12, 30)
SQUARE_OFF = dtime(15, 0)

BAR_SECONDS = 60
BAR_DELAY = 3                       # wait this long after a bar closes
STOP_POLL_SECONDS = 5               # index polling while a position is open
HISTORY_PACE = 0.55                 # seconds between history retries
SIGNAL_MAX_AGE = 40                 # seconds after its close a signal bar may still be traded

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path("strategies") / "state"
STATE_FILE = STATE_DIR / "banknifty_cluster_1m.json"

_shutdown = False
_prior_bars: dict = {}              # {"date": today, "frame": prior sessions' bars}


# =============================================================================
# HELPERS
# =============================================================================

def log(msg: str) -> None:
    print(f"[{datetime.now(IST):%Y-%m-%d %H:%M:%S IST}] {msg}", flush=True)


def _on_signal(signum, _frame):
    global _shutdown
    _shutdown = True
    log(f"signal {signum} received, shutting down")


def _api_key_from_env_file() -> str | None:
    """Read OPENALGO_API_KEY straight from the project .env, or None."""
    seen = set()
    candidates = [Path.cwd() / ".env"]
    candidates += [parent / ".env" for parent in Path(__file__).resolve().parents]
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip() != "OPENALGO_API_KEY":
                continue
            value = value.strip().strip("'\"").strip()
            if value:
                return value
    return None


def build_client() -> api:
    key = os.getenv("OPENALGO_API_KEY")
    if not key:
        key = _api_key_from_env_file()
        if key:
            log("OPENALGO_API_KEY was not injected by the host; read it from .env")
    if not key:
        log("FATAL: OPENALGO_API_KEY is neither in the environment nor in any .env")
        sys.exit(1)
    return api(api_key=key, host=os.getenv("HOST_SERVER") or
               os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"))


def ok(resp) -> bool:
    return isinstance(resp, dict) and resp.get("status") == "success"


# =============================================================================
# MARKET DATA
# =============================================================================

def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.tz_localize(IST) if frame.index.tz is None else frame.tz_convert(IST)


def fetch_today(client, retries: int = 3) -> pd.DataFrame:
    """Today's completed BANKNIFTY 1m bars (the still-forming newest bar is dropped)."""
    today = str(datetime.now(IST).date())
    frame = pd.DataFrame()
    for attempt in range(1, retries + 1):
        try:
            result = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE,
                                    interval=INTERVAL, start_date=today, end_date=today)
        except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
            log(f"history raised {exc!r}")
            result = None
        if isinstance(result, pd.DataFrame) and not result.empty:
            frame = result
            break
        time.sleep(HISTORY_PACE * (2 ** attempt))
    if frame.empty:
        log(f"history {INDEX_EXCHANGE}/{UNDERLYING}: no bars after {retries} attempts")
        return frame
    frame = _clean(frame)
    cutoff = datetime.now(IST) - timedelta(seconds=BAR_SECONDS)
    frame = frame[(frame.index <= cutoff) & (frame.index.time >= SESSION_OPEN)]
    # A junk bar whose range dwarfs the rest would swallow every cluster after
    # it; the opening bar is exempt (a gap or opening rush is genuinely wide).
    if len(frame) >= 5:
        span = frame["high"] - frame["low"]
        opening = frame.index.time == SESSION_OPEN
        absurd = (span > 10.0 * span.median()) & ~opening
        for stamp in frame.index[absurd]:
            log(f"dropping implausible bar {stamp:%H:%M}: range {float(span[stamp]):.2f}")
        frame = frame[~absurd]
    return frame


def fetch_prior(client) -> pd.DataFrame | None:
    """Completed 1m bars of the sessions before today, fetched once a day."""
    today = datetime.now(IST).date()
    if _prior_bars.get("date") == today:
        return _prior_bars["frame"]
    try:
        frame = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE, interval=INTERVAL,
                               start_date=str(today - timedelta(days=ATR_WARMUP_DAYS)),
                               end_date=str(today - timedelta(days=1)))
    except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
        log(f"prior bars raised {exc!r}")
        return None
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        log(f"prior bars unavailable: {frame if not isinstance(frame, pd.DataFrame) else 'empty'}")
        return None
    frame = _clean(frame)
    frame = frame[(frame.index.date < today) & (frame.index.time >= SESSION_OPEN)
                  & (frame.index.time <= dtime(15, 29))]
    _prior_bars.update(date=today, frame=frame)
    log(f"cached {len(frame)} prior 1m bars over {len(set(frame.index.date))} sessions for the ATR")
    return frame


def atr_now(prior: pd.DataFrame, frame: pd.DataFrame) -> float | None:
    """Wilder ATR(ATR_PERIOD) at the last bar of `frame`, carried across days."""
    bars = pd.concat([prior, frame]).sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    if len(bars) < 3 * ATR_PERIOD:
        return None
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(),
                    (bars["low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean().iloc[-1])


def quote_ltp(client, symbol: str, exchange: str) -> float | None:
    try:
        q = client.quotes(symbol=symbol, exchange=exchange)
    except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
        log(f"quote raised {exc!r} for {symbol}")
        return None
    if not ok(q):
        return None
    return float((q.get("data") or {}).get("ltp") or 0) or None


def index_ltp(client) -> float | None:
    return quote_ltp(client, UNDERLYING, INDEX_EXCHANGE)


def read_vix(client) -> float | None:
    return quote_ltp(client, "INDIAVIX", "NSE_INDEX")


def read_bank_breadth(client) -> tuple[int, int] | None:
    """BANKNIFTY banks advancing and declining against each bank's previous close.

    Returns:
        (advancers, decliners), or None when fewer than BREADTH_MIN_STOCKS
        banks return a usable quote.
    """
    symbols = [{"symbol": s, "exchange": "NSE"} for s in BREADTH_BANKS]
    try:
        q = client.multiquotes(symbols=symbols)
    except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
        log(f"bank breadth multiquotes raised {exc!r}")
        return None
    if not ok(q):
        log(f"bank breadth multiquotes failed: {q}")
        return None
    advancers = decliners = readable = 0
    for item in q.get("results") or []:
        d = item.get("data") or {}
        try:
            ltp = float(d.get("ltp") or 0)
            prev = float(d.get("prev_close") or 0)
        except (TypeError, ValueError):
            continue
        if ltp <= 0 or prev <= 0:
            continue
        readable += 1
        if ltp > prev:
            advancers += 1
        elif ltp < prev:
            decliners += 1
    if readable < BREADTH_MIN_STOCKS:
        log(f"bank breadth: only {readable}/{len(BREADTH_BANKS)} quotes readable")
        return None
    return advancers, decliners


def nearest_expiry(client) -> str | None:
    """Nearest option expiry AFTER today, compact form such as 30DEC26."""
    try:
        e = client.expiry(symbol=UNDERLYING, exchange=FO_EXCHANGE, instrumenttype="options")
    except Exception as exc:  # noqa: BLE001
        log(f"expiry lookup raised {exc!r}")
        return None
    if not ok(e) or not e.get("data"):
        log(f"expiry lookup failed: {e}")
        return None
    today = datetime.now(IST).date()
    dated = []
    for dashed in e["data"]:
        try:
            dated.append((datetime.strptime(dashed, "%d-%b-%y").date(), dashed))
        except (TypeError, ValueError):
            continue
    for day, dashed in sorted(dated):
        if day > today:
            return dashed.replace("-", "").upper()
    log("no listed expiry after today")
    return None


def resolve_leg(client, option_type: str) -> dict | None:
    """Reference option ITM_POINTS in the money on the nearest expiry after today."""
    expiry = nearest_expiry(client)
    if not expiry:
        return None
    try:
        r = client.optionsymbol(underlying=UNDERLYING, exchange=INDEX_EXCHANGE,
                                expiry_date=expiry, offset="ATM", option_type=option_type)
    except Exception as exc:  # noqa: BLE001
        log(f"optionsymbol raised {exc!r}")
        return None
    if not ok(r):
        log(f"optionsymbol {option_type} failed: {r}")
        return None
    prefix = f"{UNDERLYING}{expiry}"
    atm_symbol = r["symbol"]
    try:
        atm = float(atm_symbol[len(prefix):-2])
    except ValueError:
        log(f"cannot read the strike from {atm_symbol}")
        return None
    strike = atm - ITM_POINTS if option_type == "CE" else atm + ITM_POINTS
    symbol = f"{prefix}{strike:g}{option_type}"
    s = client.symbol(symbol=symbol, exchange=FO_EXCHANGE)
    if not ok(s):
        log(f"{symbol} ({ITM_POINTS} pts ITM of {atm_symbol}) is not listed: {s}")
        return None
    return {"symbol": symbol, "lotsize": int(r.get("lotsize") or 0)}


# =============================================================================
# SIGNAL
# =============================================================================

def scan(frame: pd.DataFrame, start: int) -> tuple[dict | None, dict | None]:
    """Walk today's bars from `start`, checking the box height on every bar.

    Returns:
        (signal on the LAST completed bar or None, the cluster that bar was
        tested against or None). Breakouts on earlier bars are ignored, as the
        backtest ignores a breakout it could not take.
    """
    hi = frame["high"].to_numpy(float)
    lo = frame["low"].to_numpy(float)
    cl = frame["close"].to_numpy(float)
    n = len(cl)
    s = start
    cluster = None
    for i in range(start, n):
        if i - s >= MIN_CANDLES:
            box_hi, box_lo = hi[s:i].max(), lo[s:i].min()
            cluster = {"candles": i - s, "high": float(box_hi), "low": float(box_lo),
                       "from": frame.index[s].strftime("%H:%M")}
            if i == n - 1:
                if cl[i] > box_hi:
                    return {"direction": "long", **cluster}, cluster
                if cl[i] < box_lo:
                    return {"direction": "short", **cluster}, cluster
        limit = BOX_PCT * cl[i]
        while s < i and hi[s:i + 1].max() - lo[s:i + 1].min() > limit:
            s += 1
    if n > start and n - s >= 1:
        return None, {"candles": n - s, "high": float(hi[s:n].max()), "low": float(lo[s:n].min()),
                      "from": frame.index[s].strftime("%H:%M")}
    return None, cluster


def day_position(frame: pd.DataFrame, long: bool) -> float | None:
    high, low = float(frame["high"].max()), float(frame["low"].min())
    close = float(frame["close"].iloc[-1])
    if not high > low:
        return None
    pos = (close - low) / (high - low)
    return pos if long else 1.0 - pos


def prior_move_pct(frame: pd.DataFrame, long: bool) -> float | None:
    """How far, in %, the index has already run the trade's way today.

    Args:
        frame: today's completed bars, the breakout bar last.
        long: True measures up from the day's low, False down from its high.

    Returns:
        The move from the day's opposite extreme to the last close, None if unreadable.
    """
    close = float(frame["close"].iloc[-1])
    if long:
        low = float(frame["low"].min())
        return (close - low) / low * 100 if low > 0 else None
    high = float(frame["high"].max())
    return (high - close) / high * 100 if high > 0 else None


# =============================================================================
# STATE
# =============================================================================

def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError) as exc:
            log(f"state unreadable ({exc}), starting clean")
    return {}


def save_state(state: dict) -> None:
    """Persist state, but never let a disk problem end the session."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, default=str))
        os.replace(tmp, STATE_FILE)
    except (OSError, TypeError, ValueError) as exc:
        log(f"could not persist state ({exc}); carrying on in memory")


def fresh_day(state: dict, today: str) -> dict:
    if state.get("date") != today:
        state = {"date": today, "trades": 0, "position": None, "cluster_from": None, "closed": []}
    return state


def next_bar_start(stamp: datetime) -> datetime:
    epoch = int(stamp.timestamp())
    return datetime.fromtimestamp(epoch - epoch % BAR_SECONDS, IST) + timedelta(seconds=BAR_SECONDS)


# =============================================================================
# PAPER POSITION
# =============================================================================

def open_position(client, state: dict, sig: dict, bar_time, close: float, atr: float) -> None:
    long = sig["direction"] == "long"
    entry = index_ltp(client) or close
    edge = sig["low"] if long else sig["high"]
    cap = MAX_INITIAL_RISK_ATR * atr
    s0 = max(edge, entry - cap) if long else min(edge, entry + cap)
    if (entry <= s0) if long else (entry >= s0):
        log(f"skip {sig['direction']}: entry {entry:.2f} already beyond the box edge {edge:.2f}")
        return
    r = abs(entry - s0)
    d = 1 if long else -1
    stop = entry - d * STOP_R * r
    leg = resolve_leg(client, "CE" if long else "PE")
    premium = quote_ltp(client, leg["symbol"], FO_EXCHANGE) if leg else None
    entry_bar = next_bar_start(bar_time.to_pydatetime())
    state["position"] = {
        "direction": sig["direction"], "entry": entry, "signal_close": close, "r": r, "stop": stop,
        "best": entry, "locked": False, "bars_done": 0, "entry_bar": entry_bar.isoformat(),
        "entry_time": datetime.now(IST).isoformat(), "atr": atr,
        "box": [sig["low"], sig["high"]], "symbol": leg["symbol"] if leg else None,
        "lotsize": leg["lotsize"] if leg else 0, "premium_in": premium,
    }
    state["trades"] = state.get("trades", 0) + 1
    log(f"PAPER {sig['direction'].upper()}: BANKNIFTY {entry:.2f} (signal close {close:.2f}), "
        f"box {sig['low']:.2f}-{sig['high']:.2f}, R {r:.2f} pts, stop {stop:.2f} ({STOP_R:g}R), "
        f"lock at {entry + d * LOCK_AT_R * r:.2f} -> {entry + d * LOCK_TO_R * r:.2f}; "
        f"{leg['symbol'] if leg else 'no option resolved'} premium "
        f"{f'{premium:.2f}' if premium else 'unknown'}")


def close_position(client, state: dict, price: float, why: str, exit_bar: datetime) -> None:
    pos = state["position"]
    long = pos["direction"] == "long"
    gross = (price - pos["entry"]) if long else (pos["entry"] - price)
    prem_out = quote_ltp(client, pos["symbol"], FO_EXCHANGE) if pos.get("symbol") else None
    opt = ""
    if pos.get("premium_in") and prem_out:
        rs = (prem_out - pos["premium_in"]) * (pos.get("lotsize") or 0)
        opt = (f"; option {pos['symbol']} {pos['premium_in']:.2f} -> {prem_out:.2f} "
               f"= Rs {rs:+,.0f} a lot (before charges)")
    slip = ""
    if why == "stop":
        gap = (pos["stop"] - price) if long else (price - pos["stop"])
        slip = f", stop {pos['stop']:.2f}, slippage {gap:+.2f} pts"
    state["closed"].append({"direction": pos["direction"], "entry": pos["entry"], "exit": price,
                            "gross": gross, "why": why, "stop": pos["stop"],
                            "entry_time": pos["entry_time"], "exit_time": datetime.now(IST).isoformat(),
                            "premium_in": pos.get("premium_in"), "premium_out": prem_out})
    log(f"PAPER EXIT ({why}): {pos['direction']} {pos['entry']:.2f} -> {price:.2f} = {gross:+.2f} pts "
        f"gross, {gross - COST_PTS:+.2f} after {COST_PTS:g} pts cost{slip}{opt}")
    state["position"] = None
    state["cluster_from"] = next_bar_start(exit_bar).isoformat()


def manage_bars(client, state: dict, frame: pd.DataFrame) -> None:
    """Replay every completed bar since entry not yet processed, in backtest order."""
    pos = state.get("position")
    if not pos:
        return
    long = pos["direction"] == "long"
    d = 1 if long else -1
    since = frame[frame.index >= pd.Timestamp(pos["entry_bar"])]
    for k in range(pos["bars_done"], len(since)):
        bar = since.iloc[k]
        stamp = since.index[k].to_pydatetime()
        n = k + 1
        hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
        if (lo <= pos["stop"]) if long else (hi >= pos["stop"]):
            log(f"bar {stamp:%H:%M} traded through the stop {pos['stop']:.2f} between polls")
            close_position(client, state, pos["stop"], "stop", stamp)
            return
        pos["best"] = max(pos["best"], hi) if long else min(pos["best"], lo)
        mfe = (pos["best"] - pos["entry"]) * d
        if not pos["locked"] and mfe >= LOCK_AT_R * pos["r"]:
            lvl = pos["entry"] + d * LOCK_TO_R * pos["r"]
            pos["stop"] = max(pos["stop"], lvl) if long else min(pos["stop"], lvl)
            pos["locked"] = True
            log(f"lock armed at bar {n} (best +{mfe:.2f} pts): stop -> {pos['stop']:.2f}")
        if not pos["locked"] and n >= TIGHTEN_BARS:
            lvl = pos["entry"] - d * TIGHTEN_R * pos["r"]
            new = max(pos["stop"], lvl) if long else min(pos["stop"], lvl)
            if new != pos["stop"]:
                pos["stop"] = new
                log(f"bar {n} without a lock: stop tightened to {new:.2f} ({TIGHTEN_R:g}R)")
        pos["bars_done"] = n
        if n == TIME_STOP_BARS and mfe < TIME_STOP_R * pos["r"]:
            log(f"time stop: bar {n}, best only {mfe:+.2f} pts (< {TIME_STOP_R:g}R)")
            close_position(client, state, cl, "time-stop", stamp)
            return


def watch_stop(client, state: dict, deadline: float) -> None:
    """Poll the index between bars; a print through the stop exits at that print."""
    while not _shutdown and time.monotonic() + STOP_POLL_SECONDS < deadline:
        pos = state.get("position")
        if not pos or datetime.now(IST).time() >= SQUARE_OFF:
            return
        time.sleep(STOP_POLL_SECONDS)
        price = index_ltp(client)
        if price is None:
            continue
        long = pos["direction"] == "long"
        if (price <= pos["stop"]) if long else (price >= pos["stop"]):
            close_position(client, state, price, "stop", datetime.now(IST))
            save_state(state)


# =============================================================================
# MAIN
# =============================================================================

def cycle(client, state: dict) -> dict:
    now = datetime.now(IST)
    state = fresh_day(state, str(now.date()))
    if state.get("position") and now.time() >= SQUARE_OFF:
        close_position(client, state, index_ltp(client) or state["position"]["entry"], "square-off", now)
        return state
    frame = fetch_today(client)
    if frame.empty:
        return state
    if state.get("position"):
        manage_bars(client, state, frame)
        if state.get("position"):
            pos = state["position"]
            log(f"bar {frame.index[-1]:%H:%M} close {float(frame['close'].iloc[-1]):.2f} | holding "
                f"{pos['direction']} {pos['entry']:.2f}, stop {pos['stop']:.2f}, bar {pos['bars_done']}"
                f"{', locked' if pos['locked'] else ''}")
            return state
    bar_time = frame.index[-1]
    close = float(frame["close"].iloc[-1])
    start = 0
    if state.get("cluster_from"):
        start = int((frame.index < pd.Timestamp(state["cluster_from"])).sum())
    sig, cluster = scan(frame, start)
    ctext = (f"cluster {cluster['candles']} from {cluster['from']} "
             f"{cluster['low']:.2f}-{cluster['high']:.2f}" if cluster else "no cluster")
    if not sig:
        log(f"bar {bar_time:%H:%M} close {close:.2f} | {ctext}")
        return state
    long = sig["direction"] == "long"
    entry_bar = next_bar_start(bar_time.to_pydatetime())
    age = (now - (bar_time.to_pydatetime() + timedelta(seconds=BAR_SECONDS))).total_seconds()
    why = []
    if age > SIGNAL_MAX_AGE:
        why.append(f"signal {age:.0f}s old")
    if not (NO_NEW_ENTRY_BEFORE <= entry_bar.time() <= NO_NEW_ENTRY_AFTER):
        why.append(f"entry {entry_bar:%H:%M} outside {NO_NEW_ENTRY_BEFORE:%H:%M}-{NO_NEW_ENTRY_AFTER:%H:%M}")
    if state.get("trades", 0) >= MAX_TRADES_PER_DAY:
        why.append(f"{MAX_TRADES_PER_DAY} trades already today")
    prior = fetch_prior(client)
    atr = atr_now(prior, frame) if prior is not None else None
    box = sig["high"] - sig["low"]
    bar_rng = float(frame["high"].iloc[-1] - frame["low"].iloc[-1])
    dpos = day_position(frame, long)
    vix = read_vix(client)
    if atr is None or not math.isfinite(atr) or atr <= 0:
        why.append("ATR unreadable")
    else:
        if bar_rng < MIN_BAR_ATR * atr:
            why.append(f"bar {bar_rng / atr:.2f}x ATR < {MIN_BAR_ATR:g}")
        if not (MIN_BOX_ATR * atr <= box <= MAX_BOX_ATR * atr):
            why.append(f"box {box / atr:.2f}x ATR outside {MIN_BOX_ATR:g}-{MAX_BOX_ATR:g}")
    if dpos is None or dpos < MIN_DAY_POSITION:
        why.append(f"day position {dpos if dpos is None else round(dpos, 2)} < {MIN_DAY_POSITION:g}")
    if MAX_PRIOR_MOVE_PCT is not None:
        moved = prior_move_pct(frame, long)
        if moved is None or moved >= MAX_PRIOR_MOVE_PCT:
            shown_mv = "unreadable" if moved is None else f"{moved:.2f}%"
            why.append(f"already moved {shown_mv} from the day's {'low' if long else 'high'} "
                       f">= {MAX_PRIOR_MOVE_PCT:g}%")
    if vix is None or not VIX_MIN < vix <= VIX_MAX:
        why.append(f"VIX {vix} not in ({VIX_MIN:g}, {VIX_MAX:g}]")
    btext = ""
    if BREADTH_MIN is not None:
        breadth = read_bank_breadth(client)
        if breadth is None:
            why.append("bank breadth unreadable")
            btext = ", banks unreadable"
        else:
            adv, dec = breadth
            lean = adv / max(dec, 1) if long else dec / max(adv, 1)
            btext = f", banks {adv} up / {dec} down"
            if lean < BREADTH_MIN:
                why.append(f"bank breadth {lean:.2f}x with the trade < {BREADTH_MIN:g}x")
    head = (f"bar {bar_time:%H:%M} close {close:.2f} | {sig['direction'].upper()} breakout of {ctext}"
            f" | ATR {atr if atr is None else round(atr, 2)}, VIX {vix}{btext}")
    if why:
        log(f"{head} | skipped: {'; '.join(why)}")
        return state
    log(f"{head} | all gates pass")
    open_position(client, state, sig, bar_time, close, atr)
    return state


def sleep_to_next_bar(client=None, state: dict | None = None) -> None:
    now = datetime.now(IST)
    epoch = int(now.timestamp())
    wait = BAR_SECONDS - (epoch % BAR_SECONDS) + BAR_DELAY
    deadline = time.monotonic() + wait
    if client is not None and state is not None and state.get("position"):
        watch_stop(client, state, deadline)
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)


def summary(state: dict) -> None:
    closed = state.get("closed") or []
    if not closed:
        log("day summary: no paper trades")
        return
    gross = sum(t["gross"] for t in closed)
    wins = sum(1 for t in closed if t["gross"] - COST_PTS > 0)
    rs = [(t["premium_out"] - t["premium_in"]) for t in closed if t.get("premium_in") and t.get("premium_out")]
    opt = f", option premium {sum(rs):+.2f} per unit over {len(rs)} trades" if rs else ""
    log(f"day summary: {len(closed)} paper trades, {wins} wins after cost, index {gross:+.2f} pts gross, "
        f"{gross - COST_PTS * len(closed):+.2f} after cost{opt}")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    log(f"{STRATEGY_TAG} starting, PAPER ONLY - no order is ever sent: >= {MIN_CANDLES} 1m candles "
        f"in a {BOX_PCT:.2%} box; gates VIX {VIX_MIN:g}-{VIX_MAX:g}, bar >= {MIN_BAR_ATR:g}x ATR{ATR_PERIOD}, "
        f"day position >= {MIN_DAY_POSITION:g}, bank breadth "
        f"{'off' if BREADTH_MIN is None else f'>= {BREADTH_MIN:g}x with the trade'}, box {MIN_BOX_ATR:g}-{MAX_BOX_ATR:g}x ATR; stop {STOP_R:g}R "
        f"(R capped at {MAX_INITIAL_RISK_ATR:g}x ATR), lock +{LOCK_AT_R:g}R -> +{LOCK_TO_R:g}R, time stop bar "
        f"{TIME_STOP_BARS} if < +{TIME_STOP_R:g}R, tighten to {TIGHTEN_R:g}R at bar {TIGHTEN_BARS}; entries "
        f"{NO_NEW_ENTRY_BEFORE:%H:%M}-{NO_NEW_ENTRY_AFTER:%H:%M}, max {MAX_TRADES_PER_DAY}, square-off "
        f"{SQUARE_OFF:%H:%M}; reference option {ITM_POINTS} pts ITM, nearest expiry after today")
    state = load_state()
    try:
        while not _shutdown:
            now = datetime.now(IST)
            if now.time() < SESSION_OPEN:
                sleep_to_next_bar()
                continue
            state = fresh_day(state, str(now.date()))
            if now.time() >= SQUARE_OFF and not state.get("position"):
                summary(state)
                log("past square-off with nothing open; done for the day")
                return 0
            try:
                state = cycle(client, state)
            except Exception as exc:  # noqa: BLE001 - one bad bar must not kill the day
                log(f"cycle failed: {exc!r}")
            save_state(state)
            sleep_to_next_bar(client, state)
    finally:
        save_state(state)
    log("shut down cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())

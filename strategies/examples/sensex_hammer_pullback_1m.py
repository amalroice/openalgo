"""SENSEX 1-minute hammer pullback, held to 15:00. PAPER ONLY: this script contains no order code.

Built 2026-12-16 from backtesting/fib_retrace/scalp.py (leg 0.4, zone 38-62%, hammer, hold, trend side).

Rule, on SENSEX SPOT 1-minute candles of today, at each candle close (short is the mirror):
    1. Strong move: B = highest high of the last 60 candles, A = lowest low before it (up to 60 candles
       back, today only). B - A must be at least 0.4 x the average daily range of the last 14 sessions.
    2. Pullback: the lowest low P after B has given back 38.2% to 61.8% of the move.
    3. Hammer: this candle makes P, its lower wick is at least 2 x its body and half its range, and it
       closes in the top 40% of its range.
    4. Side: the close is above today's 09:15 open (below it for a short).
    5. Enter right after the candle closes, 09:30 to 14:45. One position at a time, one trade per B.
    6. Stop: 0.005% of price beyond P, on the index. No target. Exit at 15:00.

Backtest, 2021-01 to 2026-12-15, one lot in index points (about 2.3 trades a week, median stop 27 pts):
    cost 2 pts: PF 1.92, cost 10 pts: PF 1.46; win rate about 14%, every year positive.
    Estimated with option prices and charges, last two years: PF 1.36, Rs +33,890; five trades made most
    of it. It was the pick of about 6,000 variants, so expect less on paper.

Records the 100-pt ITM weekly option the trade would buy, at the real ASK in and the real BID out.
Trades go to strategies/state/sensex_hammer_pullback_1m.json and, one line each, to the .csv beside it.

Note on logging: the strategy host captures stdout to log/strategies/, so print() is the logging
channel here (host contract).
"""

from __future__ import annotations

import csv
import json
import os
import signal
import sys
import time
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from openalgo import api

# =============================================================================
# CONFIGURATION  (per-strategy env vars do not exist in the host - edit here)
# =============================================================================

STRATEGY_TAG = "SENSEX_HAMMER_PULLBACK_1M"
UNDERLYING = "SENSEX"
INDEX_EXCHANGE = "BSE_INDEX"
FO_EXCHANGE = "BFO"
LOTS = 1
ITM_POINTS = 100                    # reference option: this far in the money (CE below ATM, PE above)

LOOKBACK = 60                       # candles searched for the top, and again for the start of the move
LEG_ADR = 0.4                       # smallest move, in average daily ranges
ADR_DAYS = 14
ZONE = (0.382, 0.618)               # share of the move given back: from (included) to (not included)
WICK_BODY = 2.0                     # hammer: wick at least this x body
WICK_RANGE = 0.5                    # ... and this share of the candle's range
CLOSE_FROM_TOP = 0.4                # ... and the close within this share of the range from its top
STOP_PAD = 0.00005                  # stop beyond the pullback extreme, share of price
COST_PTS = 10.0                     # usual SENSEX round-trip cost in index points (summary only)

SESSION_OPEN = dtime(9, 15)
LAST_BAR_OPEN = dtime(15, 29)       # Angel can add a closing-print bar after this
FIRST_ENTRY = dtime(9, 30)
LAST_ENTRY = dtime(14, 45)
SQUARE_OFF = dtime(15, 0)

BAR_DELAY = 3                       # seconds after a candle closes before reading it
BAR_RETRIES = 6                     # reads, 2 s apart, while the newest candle is still missing
SIGNAL_MAX_AGE = 40                 # seconds after its close that a signal may still be taken
STOP_POLL_SECONDS = 2
HISTORY_DAYS = 40                   # calendar days of 5m history for the 14-session range

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "sensex_hammer_pullback_1m.json"
TRADES_CSV = STATE_DIR / "sensex_hammer_pullback_1m_trades.csv"

_shutdown = False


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
    candidates = [Path.cwd() / ".env"] + [p / ".env" for p in Path(__file__).resolve().parents]
    for path in dict.fromkeys(candidates):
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
            if name.strip() == "OPENALGO_API_KEY" and value.strip().strip("'\""):
                return value.strip().strip("'\"")
    return None


def build_client() -> api:
    key = os.getenv("OPENALGO_API_KEY") or _api_key_from_env_file()
    if not key:
        log("FATAL: OPENALGO_API_KEY is neither in the environment nor in any .env")
        sys.exit(1)
    return api(api_key=key, host=os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"))


def ok(resp) -> bool:
    return isinstance(resp, dict) and resp.get("status") == "success"


def at(day: date, t: dtime) -> datetime:
    return datetime.combine(day, t, tzinfo=IST)


def sleep_until(t: datetime) -> bool:
    while not _shutdown:
        left = (t - datetime.now(IST)).total_seconds()
        if left <= 0:
            return True
        time.sleep(min(15.0, left))
    return False


# =============================================================================
# PURE LOGIC  (checked against the backtest by backtesting/fib_retrace/check_paper_script.py)
# =============================================================================

def in_session(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame.index.time >= SESSION_OPEN) & (frame.index.time <= LAST_BAR_OPEN)]


def average_daily_range(frame: pd.DataFrame, today: date) -> float | None:
    """Mean high-low of the last ADR_DAYS sessions before today, or None."""
    prev = in_session(frame)
    prev = prev[(prev.index.date < today) & (prev.index.dayofweek < 5)]
    rng = prev.groupby(prev.index.date).agg(h=("high", "max"), lo=("low", "min"))
    if len(rng) < ADR_DAYS:
        return None
    return float((rng["h"] - rng["lo"]).iloc[-ADR_DAYS:].mean())


def find_signal(o, h, lo, c, adr: float, used: dict) -> dict | None:
    """Signal on the LAST candle of today's completed candles (plain sequences from 09:15), or None.

    used maps side (1 / -1) to the position of the last B already traded, or None.
    """
    i = len(c) - 1
    if i < 4 or not adr > 0:
        return None
    for s in (1, -1):
        top, bot = ([s * x for x in h], [s * x for x in lo]) if s > 0 else ([-x for x in lo], [-x for x in h])
        b = max(range(max(0, i - LOOKBACK), i + 1), key=lambda j: (top[j], j))
        if i - b < 2 or b == 0 or used.get(s) == b:
            continue
        a = min(range(max(0, b - LOOKBACK), b + 1), key=lambda j: (bot[j], -j))
        leg = top[b] - bot[a]
        if a == b or leg < LEG_ADR * adr:
            continue
        low = min(bot[b + 1:i + 1])
        depth = (top[b] - low) / leg
        if not ZONE[0] <= depth < ZONE[1] or s * (c[i] - o[0]) <= 0:
            continue
        first_low = bot.index(low, b + 1)
        rng, body, wick = top[i] - bot[i], abs(c[i] - o[i]), min(s * o[i], s * c[i]) - bot[i]
        if (first_low == i and rng > 0 and wick >= WICK_BODY * body and wick >= WICK_RANGE * rng
                and top[i] - s * c[i] <= CLOSE_FROM_TOP * rng):
            return {"side": s, "a": a, "b": b, "extreme": s * low, "leg": leg, "depth": depth}
    return None


def stop_price(side: int, extreme: float, entry: float) -> float:
    return extreme - side * STOP_PAD * entry


# =============================================================================
# MARKET DATA AND OPTIONS
# =============================================================================

def fetch(client, interval: str, start: date, end: date) -> pd.DataFrame:
    try:
        res = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE, interval=interval,
                             start_date=str(start), end_date=str(end))
    except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
        log(f"history raised {exc!r}")
        return pd.DataFrame()
    if not isinstance(res, pd.DataFrame) or res.empty:
        return pd.DataFrame()
    res = res[~res.index.duplicated(keep="last")].sort_index()
    res.index = pd.to_datetime(res.index)
    res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
    return in_session(res)


def todays_bars(client, newest: datetime) -> pd.DataFrame:
    """Today's candles up to the one that starts at `newest`, re-read while that one is missing."""
    bars = pd.DataFrame()
    for _ in range(BAR_RETRIES):
        got = fetch(client, "1m", newest.date(), newest.date())
        if not got.empty:
            bars = got[(got.index.date == newest.date()) & (got.index <= newest)]
            if len(bars) and bars.index[-1] == newest:
                break
        time.sleep(2)
    return bars


def index_ltp(client) -> float | None:
    try:
        q = client.quotes(symbol=UNDERLYING, exchange=INDEX_EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"quote {UNDERLYING} raised {exc!r}")
        return None
    return float((q.get("data") or {}).get("ltp") or 0) or None if ok(q) else None


def book(client, symbol: str) -> dict:
    """Top of book for the option: bid, ask, ltp (None when unknown)."""
    try:
        d = client.depth(symbol=symbol, exchange=FO_EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"depth {symbol} raised {exc!r}")
        return {}
    if not ok(d):
        log(f"depth {symbol} failed: {d}")
        return {}
    data = d.get("data") or {}
    b, a = (data.get("bids") or [{}])[0], (data.get("asks") or [{}])[0]
    return {"bid": float(b.get("price") or 0) or None, "ask": float(a.get("price") or 0) or None,
            "ltp": float(data.get("ltp") or 0) or None}


def nearest_expiry(client) -> str | None:
    """Nearest SENSEX option expiry AFTER today, as 'DDMMMYY'."""
    try:
        e = client.expiry(symbol=UNDERLYING, exchange=FO_EXCHANGE, instrumenttype="options")
    except Exception as exc:  # noqa: BLE001
        log(f"expiry lookup raised {exc!r}")
        return None
    today, dated = datetime.now(IST).date(), []
    for dashed in (e.get("data") or []) if ok(e) else []:
        try:
            dated.append((datetime.strptime(dashed, "%d-%b-%y").date(), dashed))
        except (TypeError, ValueError):
            continue
    later = sorted(x for x in dated if x[0] > today)
    if not later:
        log(f"expiry lookup gave nothing after today: {e}")
        return None
    return later[0][1].replace("-", "").upper()


def resolve_option(client, side: int) -> dict | None:
    """The ITM_POINTS in-the-money option: CE for a long, PE for a short."""
    expiry, opt = nearest_expiry(client), "CE" if side > 0 else "PE"
    if expiry is None:
        return None
    try:
        r = client.optionsymbol(underlying=UNDERLYING, exchange=INDEX_EXCHANGE, expiry_date=expiry,
                                offset="ATM", option_type=opt)
        if not ok(r):
            log(f"optionsymbol {opt} failed: {r}")
            return None
        prefix = f"{UNDERLYING}{expiry}"
        symbol = f"{prefix}{float(r['symbol'][len(prefix):-2]) - side * ITM_POINTS:g}{opt}"
        s = client.symbol(symbol=symbol, exchange=FO_EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"option lookup raised {exc!r}")
        return None
    if not ok(s):
        log(f"{symbol} is not listed: {s}")
        return None
    return {"symbol": symbol, "lotsize": int(r.get("lotsize") or s["data"]["lotsize"])}


# =============================================================================
# STATE
# =============================================================================

def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError) as exc:
            log(f"state unreadable ({exc!r}); starting fresh")
    return {"day": None, "position": None, "used": {}, "closed": []}


def save_state(state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        os.replace(tmp, STATE_FILE)
    except OSError as exc:
        log(f"state save failed: {exc!r}")


def append_csv(row: dict) -> None:
    try:
        new = not TRADES_CSV.exists()
        with open(TRADES_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    except OSError as exc:
        log(f"trade csv write failed: {exc!r}")


# =============================================================================
# PAPER TRADE
# =============================================================================

def enter(client, state: dict, sig: dict, bars: pd.DataFrame) -> None:
    side, b_time = sig["side"], bars.index[sig["b"]]
    spot = index_ltp(client)
    if spot is None:
        log("signal skipped: no SENSEX price")
        return
    stop = stop_price(side, sig["extreme"], spot)
    if side * (spot - stop) <= 0:
        log(f"signal skipped: SENSEX {spot:.2f} is already past the stop {stop:.2f}")
        return
    opt = resolve_option(client, side)
    q = book(client, opt["symbol"]) if opt else {}
    state["used"][str(side)] = b_time.isoformat()
    state["position"] = p = {
        "side": side, "entry": spot, "stop": stop, "opened": datetime.now(IST).isoformat(timespec="seconds"),
        "leg": round(sig["leg"], 2), "depth": round(sig["depth"], 4), "signal_close": float(bars["close"].iloc[-1]),
        "option": opt["symbol"] if opt else None, "qty": LOTS * opt["lotsize"] if opt else 0,
        "opt_ask_in": q.get("ask"), "opt_bid_in": q.get("bid"), "opt_ltp_in": q.get("ltp")}
    save_state(state)
    log(f"PAPER OPEN {'LONG' if side > 0 else 'SHORT'} SENSEX @ {spot:.2f}: move {sig['leg']:.0f} pts from "
        f"{bars.index[sig['a']]:%H:%M} to {b_time:%H:%M}, gave back {sig['depth'] * 100:.0f}%, hammer "
        f"{bars.index[-1]:%H:%M}; stop {stop:.2f} ({abs(spot - stop):.1f} pts), hold to {SQUARE_OFF:%H:%M}; "
        f"option {p['option']} x{p['qty']} ask {p['opt_ask_in']} bid {p['opt_bid_in']}")


def leave(client, state: dict, why: str, spot: float) -> None:
    p = state["position"]
    q = book(client, p["option"]) if p["option"] else {}
    pts = p["side"] * (spot - p["entry"])
    rs = None
    buy, sell = p["opt_ask_in"], q.get("bid")
    if buy and sell:        # brokerage, STT on the sell side, exchange and other charges
        rs = (sell - buy) * p["qty"] - 40 - 0.0015 * sell * p["qty"] - 0.00035 * (buy + sell) * p["qty"]
    t = {"day": state["day"], "side": p["side"], "opened": p["opened"],
         "closed": datetime.now(IST).isoformat(timespec="seconds"), "entry": p["entry"], "stop": round(p["stop"], 2),
         "exit": spot, "pts": round(pts, 2), "why": why, "leg": p["leg"], "depth": p["depth"],
         "signal_close": p["signal_close"], "option": p["option"], "qty": p["qty"], "opt_ask_in": buy,
         "opt_bid_in": p["opt_bid_in"], "opt_bid_out": sell, "opt_ask_out": q.get("ask"),
         "opt_ltp_in": p["opt_ltp_in"], "opt_ltp_out": q.get("ltp"), "net_rs": None if rs is None else round(rs, 2)}
    state["closed"].append(t)
    state["position"] = None
    save_state(state)
    append_csv(t)
    log(f"PAPER CLOSE {'LONG' if p['side'] > 0 else 'SHORT'} SENSEX @ {spot:.2f} ({why}): {pts:+.1f} pts; option "
        f"{p['option']} ask {buy} -> bid {sell}"
        + (f" = Rs {rs:+,.0f} after charges" if rs is not None else "; option P&L unknown (missing bid or ask)"))


def check_exit(client, state: dict) -> None:
    """Close the paper position when the index is past its stop, or at 15:00."""
    p = state["position"]
    spot = index_ltp(client)
    if spot is None:
        return
    if datetime.now(IST).time() >= SQUARE_OFF:
        leave(client, state, "15:00 exit", spot)
    elif p["side"] * (spot - p["stop"]) <= 0:
        leave(client, state, f"stop {p['stop']:.2f}", spot)


def summary(state: dict) -> None:
    t = state["closed"]
    today = [x for x in t if x["day"] == state["day"]]
    log(f"day summary: {len(today)} trades, {sum(x['pts'] for x in today):+.1f} pts before cost")
    if not t:
        return
    net = [x["pts"] - COST_PTS for x in t]
    gain, loss = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    rs = [x["net_rs"] for x in t if x["net_rs"] is not None]
    log(f"all paper trades {len(t)}: win {sum(x > 0 for x in net) / len(t) * 100:.0f}%, PF "
        f"{gain / loss if loss else float('inf'):.2f} at {COST_PTS:g} pts cost, {sum(net):+.0f} pts; option at "
        f"ask / bid after charges Rs {sum(rs):+,.0f} over {len(rs)} trades")


def scan(client, state: dict, minute: datetime, adr: float) -> None:
    """Look for a signal on the candle that closed at `minute` and paper-trade it."""
    newest = minute - timedelta(minutes=1)
    bars = todays_bars(client, newest)
    if bars.empty or bars.index[-1] != newest:
        log(f"candle {newest:%H:%M} not available; skipped")
        return
    if bars.index[0].time() != SESSION_OPEN:
        log(f"today's candles start at {bars.index[0]:%H:%M}, not 09:15; skipped")
        return
    where = {t.isoformat(): k for k, t in enumerate(bars.index)}
    used = {int(s): where.get(t) for s, t in state["used"].items()}
    sig = find_signal(*(bars[k].astype(float).tolist() for k in ("open", "high", "low", "close")), adr, used)
    if sig is None:
        return
    age = (datetime.now(IST) - minute).total_seconds()
    if age > SIGNAL_MAX_AGE:
        log(f"signal on the {newest:%H:%M} candle is {age:.0f} s old; skipped")
        return
    enter(client, state, sig, bars)


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    today = datetime.now(IST).date()
    log(f"{STRATEGY_TAG} starting, PAPER ONLY - no order code: move >= {LEG_ADR:g} x ADR{ADR_DAYS}, pullback "
        f"{ZONE[0] * 100:.1f}-{ZONE[1] * 100:.1f}%, hammer, entries {FIRST_ENTRY:%H:%M}-{LAST_ENTRY:%H:%M}, "
        f"stop beyond the pullback, hold to {SQUARE_OFF:%H:%M}")
    if today.weekday() >= 5:
        log("weekend; nothing to do")
        return 0
    state = load_state()
    if state.get("day") != str(today):
        if state.get("position"):
            log(f"paper position from {state['day']} was never closed; dropping it")
        state.update(day=str(today), position=None, used={})
        save_state(state)
    if not sleep_until(at(today, FIRST_ENTRY) - timedelta(minutes=2)):
        return 0

    adr = None
    minute = None
    while not _shutdown:
        now = datetime.now(IST)
        if now.time() >= SQUARE_OFF and not state["position"]:
            break
        if state["position"]:
            check_exit(client, state)
            time.sleep(STOP_POLL_SECONDS)
            continue
        if adr is None:
            adr = average_daily_range(fetch(client, "5m", today - timedelta(days=HISTORY_DAYS), today), today)
            if adr is None:
                log("no 14-session daily range yet; retrying in 30 s")
                time.sleep(30)
                continue
            log(f"ADR{ADR_DAYS} {adr:.0f} pts; the move must be at least {LEG_ADR * adr:.0f} pts")
        if now.time() > dtime(LAST_ENTRY.hour, LAST_ENTRY.minute, 59):
            log("entry window is over with nothing open")
            break
        this = now.replace(second=0, microsecond=0)
        if this != minute and this.time() >= FIRST_ENTRY and now >= this + timedelta(seconds=BAR_DELAY):
            minute = this
            scan(client, state, minute, adr)
            continue
        time.sleep(0.5)
    if state["position"]:
        log("stopped with a paper position open; it resumes if restarted today")
    summary(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

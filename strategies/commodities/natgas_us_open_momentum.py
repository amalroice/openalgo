"""NATURAL GAS US-open momentum: follow a big intraday move at the US stock-market open, intraday.

PAPER by default (TRADE_LIVE = False): every entry and exit is logged with the contract
price and nothing is sent. Set TRADE_LIVE = True only after checking the order quantity
with one manual order.

Built 2026-12-05 from backtesting/mcx_intraday/ideas.py (config "ANCH US930 k0.8 with s0.3
none h120"), chosen on 2016-2023 only and then checked on 2024-2026.

Rule (one trade a day at most):
    1. ATR = the average daily high-low range of the previous 14 sessions (price units).
    2. At the US stock open, 09:30 New York = 19:00 IST in US daylight time, 20:00 IST
       otherwise, take move = last 5m close before that time - today's 09:00 open.
    3. If |move| >= 0.8 x ATR, enter at market in the move's direction (up -> BUY,
       down -> SELL). Otherwise no trade today.
    4. Stop: entry -/+ 0.3 x ATR, watched on the LTP (polled every STOP_POLL_SECONDS),
       exit at market when touched. No target.
    5. Exit at market 2 hours after the US open (21:00 / 22:00 IST) if the stop was not hit.

Backtest, MCX NATURALGAS futures 2016-04..2026-12, 5m bars, entry at the 19:00/20:00 bar's
open, stop checked on every 5m bar (a bar touching it counts, a gap through it fills at the
open), cost 0.025% + 2 ticks (about 0.1% in all) a round trip, P&L in percent of price:

                          trades  per week  win%   PF    avg/trade
    2016-2023 (chosen)      198     0.49     63   1.99
    2024-2026 (checked)      77     0.50     62   1.72
    2016-2026               275     0.49     63   1.89    +0.34%
    long / short            134 / 141       61 / 65  1.65 / 2.21

    Worst trade -2.25%, best +10.7%; max drawdown 8.6% of price; longest losing run 6.
    Losing years: 2021 (-3.3%) and 2024 (-3.6%); 9 of 11 years positive.
    Replay check: backtesting/mcx_intraday/check_us_open_logic.py (275/275 trades identical).

    Neighbouring settings also pass: stop 0.5-0.8 ATR, targets 1-1.5R, all PF 1.6-2.7 in
    both windows. A smaller move (0.5 ATR) is much weaker (PF 1.16 / 1.49). It is the one
    intraday commodity rule from the 2026-12-05 search that held out of sample; about one
    trade every two weeks.

Risk, one NATGASMINI lot (250 mmBtu, Rs 250 per Rs 1 move): the stop is 0.3 x ATR. On
2026-12-04 ATR was 17.4 at Rs 337, so the stop is about Rs 5.2 = Rs 1,300 a lot plus slippage.

Note on logging: the strategy host captures stdout to log/strategies/, so print() is the
logging channel here (host contract).
"""

from __future__ import annotations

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

STRATEGY_TAG = "NATGAS_US_OPEN_MOM"
BASE = "NATGASMINI"                 # NATGASMINI (250 mmBtu) by default; NATURALGAS is 1250 mmBtu
EXCHANGE = "MCX"
PRODUCT = "MIS"                     # intraday
TRADE_LIVE = False                  # PAPER until the user switches this on
LOTS = 1
POINT_VALUE = 250.0                 # rupees per Rs 1 move, per lot (NATGASMINI 250, NATURALGAS 1250)

MOVE_ATR = 0.8                      # minimum move since the 09:00 open, in ATRs
STOP_ATR = 0.3                      # stop distance from the entry, in ATRs
HOLD_MINUTES = 120                  # exit this long after the US open
ATR_DAYS = 14
HISTORY_DAYS = 30                   # calendar days of 5m bars fetched (14 sessions + today)
ROLL_DAYS_BEFORE_EXPIRY = 3
COST_PCT = 0.1                      # backtest cost + slippage, percent a round trip (for the summary)

SESSION_OPEN = dtime(9, 0)
SIGNAL_DELAY = 5                    # seconds after the US open before reading the bars
LATE_LIMIT = 300                    # skip the day if the signal cannot be read within this many seconds
STOP_POLL_SECONDS = 2
HISTORY_PACE = 0.6

IST = ZoneInfo("Asia/Kolkata")
NYC = ZoneInfo("America/New_York")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "natgas_us_open_momentum.json"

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


# =============================================================================
# PURE LOGIC  (shared with backtesting/mcx_intraday/check_us_open_logic.py)
# =============================================================================

def us_open_ist(day: date) -> dtime:
    """09:30 New York in IST: 19:00 in US daylight time, else 20:00."""
    noon_ny = datetime(day.year, day.month, day.day, 12, tzinfo=NYC)
    return dtime(19, 0) if noon_ny.dst() else dtime(20, 0)


def atr_from_ranges(ranges: list[float]) -> float | None:
    """Mean of the last ATR_DAYS daily high-low ranges (previous sessions only)."""
    r = [x for x in ranges if x == x]
    if len(r) < ATR_DAYS:
        return None
    return sum(r[-ATR_DAYS:]) / ATR_DAYS


def signal_side(day_open: float, price: float, atr: float) -> int:
    """+1 / -1 when price has moved at least MOVE_ATR x ATR from the day's open, else 0."""
    move = price - day_open
    if abs(move) < MOVE_ATR * atr:
        return 0
    return 1 if move > 0 else -1


def stop_price(entry: float, side: int, atr: float) -> float:
    return entry - side * STOP_ATR * atr


# =============================================================================
# MARKET DATA AND CONTRACTS
# =============================================================================

def fetch_5m(client, symbol: str) -> pd.DataFrame:
    today = datetime.now(IST).date()
    for attempt in range(1, 4):
        try:
            res = client.history(symbol=symbol, exchange=EXCHANGE, interval="5m",
                                 start_date=str(today - timedelta(days=HISTORY_DAYS)), end_date=str(today))
        except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
            log(f"history raised {exc!r}")
            res = None
        if isinstance(res, pd.DataFrame) and not res.empty:
            res = res[~res.index.duplicated(keep="last")].sort_index()
            res.index = pd.to_datetime(res.index)
            res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
            return res[res.index.dayofweek < 5]
        time.sleep(HISTORY_PACE * 2 ** attempt)
    log(f"history {EXCHANGE}/{symbol}: no bars")
    return pd.DataFrame()


def read_signal(frame: pd.DataFrame, today: date, anchor: datetime):
    """(day_open, price at the anchor, atr) from 5m bars, or None if the bars are not complete."""
    if frame.empty:
        return None
    day = frame.index.date
    prev = frame[day < today]
    cur = frame[(day == today) & (frame.index < anchor)]
    if cur.empty or cur.index[-1] < anchor - timedelta(minutes=5):
        return None                       # the bar just before the anchor is not in yet
    rng = prev.groupby(prev.index.date).agg(h=("high", "max"), l=("low", "min"))
    atr = atr_from_ranges(list(rng["h"] - rng["l"]))
    if atr is None:
        return None
    return float(cur["open"].iloc[0]), float(cur["close"].iloc[-1]), atr


def active_contract(client, today: date) -> str | None:
    try:
        r = client.expiry(symbol=BASE, exchange=EXCHANGE, instrumenttype="futures")
    except Exception as exc:  # noqa: BLE001
        log(f"expiry lookup raised {exc!r}")
        return None
    if not ok(r):
        log(f"expiry lookup failed: {r}")
        return None
    exps = sorted(datetime.strptime(e, "%d-%b-%y").date() for e in r.get("data", []))
    for e in exps:
        if (e - today).days > ROLL_DAYS_BEFORE_EXPIRY:
            return f"{BASE}{e.strftime('%d%b%y').upper()}FUT"
    log(f"no {BASE} expiry more than {ROLL_DAYS_BEFORE_EXPIRY} days out in {exps}")
    return None


def lot_size(client, symbol: str) -> int | None:
    try:
        r = client.symbol(symbol=symbol, exchange=EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"symbol lookup raised {exc!r}")
        return None
    if ok(r) and r.get("data", {}).get("lotsize"):
        return int(float(r["data"]["lotsize"]))
    log(f"symbol lookup failed for {symbol}: {r}")
    return None


def ltp(client, symbol: str) -> float | None:
    try:
        q = client.quotes(symbol=symbol, exchange=EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"quote raised {exc!r}")
        return None
    if ok(q) and q.get("data", {}).get("ltp"):
        return float(q["data"]["ltp"])
    return None


# =============================================================================
# ORDERS AND STATE
# =============================================================================

def send(client, symbol: str, action: str, qty: int, why: str) -> float | None:
    """Market order (live) or a logged paper fill at LTP; returns the fill price used."""
    px = ltp(client, symbol)
    if not TRADE_LIVE:
        if px is None:
            log(f"PAPER {action} {symbol}: no LTP, not filled ({why})")
            return None
        log(f"PAPER {action} {qty} {symbol} @ {px} ({why})")
        return px
    try:
        r = client.placeorder(strategy=STRATEGY_TAG, symbol=symbol, exchange=EXCHANGE, action=action,
                              price_type="MARKET", product=PRODUCT, quantity=str(qty))
    except Exception as exc:  # noqa: BLE001
        log(f"LIVE {action} {symbol} order raised {exc!r}")
        return None
    if not ok(r):
        log(f"LIVE {action} {symbol} order rejected: {r}")
        return None
    oid = r.get("orderid")
    time.sleep(2)
    try:
        st = client.orderstatus(order_id=oid, strategy=STRATEGY_TAG)
        avg = float(st.get("data", {}).get("average_price") or 0) if ok(st) else 0
        px = avg or px
    except Exception as exc:  # noqa: BLE001
        log(f"orderstatus raised {exc!r}")
    log(f"LIVE {action} {qty} {symbol} order {oid} fill ~{px} ({why})")
    return px


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError) as exc:
            log(f"state unreadable ({exc!r}); starting flat")
    return {"position": None, "done_day": None, "closed": []}


def save_state(state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        os.replace(tmp, STATE_FILE)
    except OSError as exc:
        log(f"state save failed: {exc!r}")


def close_position(client, state, why) -> bool:
    p = state["position"]
    px = send(client, p["symbol"], "SELL" if p["side"] > 0 else "BUY", p["qty"], why)
    if px is None:
        log("exit order failed; position kept, will retry")
        return False
    pts = p["side"] * (px - p["entry"])
    pct = pts / p["entry"] * 100
    rs = pts * POINT_VALUE * LOTS
    state["closed"].append({"symbol": p["symbol"], "side": p["side"], "entry": p["entry"], "exit": px,
                            "opened": p["opened"], "closed": datetime.now(IST).isoformat(timespec="seconds"),
                            "pts": pts, "pct": pct, "rupees": rs, "why": why})
    log(f"CLOSE {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']} @ {px} ({why}): {pts:+.2f} pts, "
        f"{pct:+.2f}% gross, about Rs {rs:+,.0f} for {LOTS} lot(s) before charges")
    state["position"] = None
    save_state(state)
    return True


def summary(state) -> None:
    tot = state["closed"]
    if not tot:
        log("no trades yet")
        return
    net = [t["pct"] - COST_PCT for t in tot]
    w = sum(x for x in net if x > 0)
    lo = -sum(x for x in net if x < 0)
    log(f"all trades so far {len(tot)}, win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
        f"PF {w / lo if lo else float('inf'):.2f} after {COST_PCT}% cost, "
        f"Rs {sum(t['rupees'] for t in tot):+,.0f} gross")


# =============================================================================
# MAIN
# =============================================================================

def sleep_until(t: datetime) -> bool:
    while not _shutdown:
        left = (t - datetime.now(IST)).total_seconds()
        if left <= 0:
            return True
        time.sleep(min(30.0, left))
    return False


def watch(client, state, exit_at: datetime) -> None:
    """Poll the LTP for the stop until exit_at, then exit at market."""
    while state["position"] and not _shutdown:
        p = state["position"]
        if datetime.now(IST) >= exit_at:
            if not close_position(client, state, f"time exit {HOLD_MINUTES} min after the US open"):
                time.sleep(5)
            continue
        px = ltp(client, p["symbol"])
        if px is not None and ((p["side"] > 0 and px <= p["stop"]) or (p["side"] < 0 and px >= p["stop"])):
            if not close_position(client, state, f"stop {p['stop']:.2f} (LTP {px})"):
                time.sleep(5)
            continue
        time.sleep(STOP_POLL_SECONDS)


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    now = datetime.now(IST)
    today = now.date()
    anchor = datetime.combine(today, us_open_ist(today), tzinfo=IST)
    exit_at = anchor + timedelta(minutes=HOLD_MINUTES)
    log(f"{STRATEGY_TAG} starting, {'LIVE' if TRADE_LIVE else 'PAPER - no order is sent'}: {BASE} follow a "
        f">= {MOVE_ATR:g} x ATR{ATR_DAYS} move at the US open ({anchor:%H:%M} IST today), stop {STOP_ATR:g} ATR, "
        f"exit {exit_at:%H:%M}, {LOTS} lot(s) {PRODUCT}")
    state = load_state()
    try:
        p = state["position"]
        if p:                                     # restarted with a position open
            if p["opened"][:10] == str(today):
                log(f"resuming open {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']}, stop {p['stop']:.2f}")
                watch(client, state, exit_at)
            else:
                log("position from an earlier day in state (MIS should have been squared off); closing it")
                close_position(client, state, "stale position")
        if now.weekday() >= 5:
            log("weekend; nothing to do")
            return 0
        if state.get("done_day") == str(today):
            log("today's check is already done")
            return 0
        if not sleep_until(anchor + timedelta(seconds=SIGNAL_DELAY)):
            return 0
        if datetime.now(IST) > anchor + timedelta(seconds=LATE_LIMIT):
            log("started too late after the US open; no trade today")
            state["done_day"] = str(today)
            return 0
        contract = active_contract(client, today)
        if contract is None:
            return 0
        sig = None
        while sig is None and datetime.now(IST) <= anchor + timedelta(seconds=LATE_LIMIT) and not _shutdown:
            sig = read_signal(fetch_5m(client, contract), today, anchor)
            if sig is None:
                time.sleep(10)
        state["done_day"] = str(today)
        if sig is None:
            log("could not read today's open / last bar / 14-day ATR in time; no trade today")
            return 0
        day_open, price, atr = sig
        side = signal_side(day_open, price, atr)
        log(f"{contract}: open {day_open:.2f}, price {price:.2f}, move {price - day_open:+.2f} = "
            f"{(price - day_open) / atr:+.2f} ATR (ATR {atr:.2f}, need {MOVE_ATR:g})")
        if not side:
            log("move too small; no trade today")
            return 0
        lot = lot_size(client, contract)
        if lot is None:
            log("entry skipped: lot size unknown")
            return 0
        qty = LOTS * lot
        px = send(client, contract, "BUY" if side > 0 else "SELL", qty,
                  f"{'up' if side > 0 else 'down'} {abs(price - day_open) / atr:.2f} ATR by the US open")
        if px is None:
            log("entry failed; no trade today")
            return 0
        state["position"] = {"side": side, "symbol": contract, "qty": qty, "entry": px,
                             "stop": stop_price(px, side, atr), "atr": atr,
                             "opened": datetime.now(IST).isoformat(timespec="seconds")}
        save_state(state)
        log(f"OPEN {'LONG' if side > 0 else 'SHORT'} {contract} @ {px}, stop {state['position']['stop']:.2f} "
            f"({STOP_ATR * atr:.2f} away, about Rs {STOP_ATR * atr * POINT_VALUE * LOTS:,.0f}), exit {exit_at:%H:%M}")
        watch(client, state, exit_at)
        summary(state)
    finally:
        save_state(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

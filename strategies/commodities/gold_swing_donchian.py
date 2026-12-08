"""GOLD swing trend strategy: 1-hour 55-bar Donchian breakout, 4 x ATR trailing stop, both sides.

PAPER by default (TRADE_LIVE = False): every entry, exit and roll is logged with the
contract price and nothing is sent. Set TRADE_LIVE = True only after checking the
order quantity with one manual order (see QUANTITY below).

Built 2026-12-05 from the gold swing research (backtesting/gold_swing/swing.py,
config "1h DON n55 trail4.0 LS").

Rule (long; short is the mirror):
    1. Bars: 1-hour candles of the traded MCX futures contract, anchored at the
       09:00 open (09:00-10:00, 10:00-11:00, ...; the last one runs from 23:00
       to the session close, 23:30 or 23:55 IST depending on US daylight time).
       Bars carry across days: a breakout compares with the previous 55 hourly
       candles whichever days they fall on.
    2. Signal: an hourly candle CLOSES above the highest high of the 55 candles
       before it (short: below the lowest low).
    3. Entry: at market as soon as the signal candle completes (the backtest
       uses the next candle's open). A signal on the session's last candle is
       entered at the next session's open.
    4. Stop: a trailing stop, first set at signal close - 4 x ATR(14, hourly),
       then raised at every hourly close to close - 4 x ATR, never lowered. It is
       polled every STOP_POLL_SECONDS on the contract LTP; at the next open after
       a gap through it, the position exits at market.
    5. No target, no time exit. One position at a time; after an exit a new
       signal may be taken at the same candle's close. Positions are held
       overnight (NRML).
    6. Roll: ROLL_DAYS_BEFORE_EXPIRY calendar days before the contract's expiry
       (ahead of the tender period) the strategy moves to the next contract. An
       open position is closed and reopened the same way in the new contract,
       and the trailing stop is scaled by the price ratio of the two contracts.

Backtest, MCX GOLD futures 2016-04..2026-12, hourly bars, roll at the new
contract's open, cost 0.025% of price a round trip, P&L in percent of price:

                       trades  per week  win%   PF    yearly PF range
    2016-2026 both      419      ~0.95    48   1.90   1.1 .. 3.5 (11 of 11 years > 1)
    long only           229               51   2.28
    short only          190               45   1.57
    2016-2023 (chosen)                         1.54
    2024-2026 (checked)                        2.66

    Winners are about 2x the size of losers; it loses about half its trades.
    Neighbouring settings (40-55 bars, 2-4 ATR trail, 4-hour bars) all scored
    PF 1.5-2.3, so the edge is not one lucky setting. Not modelled: roll
    slippage, and moves on dropped thin expiry days.

Risk, one GOLDM lot (100 g, Rs 10 per Rs 1 move in the 10 g price): the 4 x ATR
hourly trail was a median 0.7-1.1% of price in 2016-2025 but 1.6% in 2026, and
2.8% on 2026-12-04 (ATR 918 at Rs 1,29,000): about Rs 37,000 a lot to the
initial stop at that volatility.

Note on logging: the strategy host captures stdout to log/strategies/, so
print() is the logging channel here (host contract).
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

STRATEGY_TAG = "GOLD_SWING_DON55"
BASE = "GOLDM"                      # GOLDM (100 g) by default; GOLD is the 1 kg contract
EXCHANGE = "MCX"
PRODUCT = "NRML"                    # positions are held overnight
TRADE_LIVE = False                  # PAPER until the user switches this on
LOTS = 1
# QUANTITY sent = LOTS x the contract's lotsize from the broker master. Angel's master
# lists GOLDM 100 and GOLD 1, so confirm with one manual order that this is what the
# broker expects before setting TRADE_LIVE = True.
POINT_VALUE = 10.0                  # rupees per Rs 1 move in the quoted price, per lot (GOLDM 10, GOLD 100)

DONCHIAN_BARS = 55                  # breakout lookback, hourly candles
TRAIL_ATR = 4.0                     # trailing stop distance in ATRs
CATCH_UP = True                     # at startup, flat: take up a trade the rule opened while the script was down
ATR_PERIOD = 14                     # ATR(14) on hourly candles, Wilder smoothing
BAR_MINUTES = 60
HISTORY_DAYS = 14                   # calendar days of 5m bars fetched to build the hourly candles
ROLL_DAYS_BEFORE_EXPIRY = 10        # move to the next contract this many days before expiry
COST_PCT = 0.025                    # backtest cost, percent of price a round trip (for the summary)

SESSION_OPEN = dtime(9, 0)
BAR_DELAY = 20                      # seconds after an hourly close before reading it
STOP_POLL_SECONDS = 10
HISTORY_PACE = 0.6

IST = ZoneInfo("Asia/Kolkata")
NYC = ZoneInfo("America/New_York")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "gold_swing_donchian.json"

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


def session_close(day: date) -> dtime:
    """MCX international-linked commodities close 23:30 IST in US daylight time, else 23:55."""
    noon_ny = datetime(day.year, day.month, day.day, 12, tzinfo=NYC)
    return dtime(23, 30) if noon_ny.dst() else dtime(23, 55)


# =============================================================================
# PURE LOGIC  (shared with backtesting/gold_swing/check_live_logic.py)
# =============================================================================

def hourly_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Hourly candles anchored at 09:00 IST from 5m (or 1m) bars; index = candle start."""
    m = (frame.index.hour - 9) * 60 + frame.index.minute
    frame = frame[m >= 0]
    m = m[m >= 0]
    start = (pd.Series(frame.index.normalize(), index=frame.index)
             + pd.to_timedelta((m // BAR_MINUTES) * BAR_MINUTES + 540, "min"))
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return frame.groupby(start.to_numpy()).agg(agg).sort_index()


def atr_series(bars: pd.DataFrame) -> pd.Series:
    prev = bars["close"].shift(1).fillna(bars["close"])
    tr = pd.concat([bars["high"], prev], axis=1).max(axis=1) - pd.concat([bars["low"], prev], axis=1).min(axis=1)
    return tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()


def signal_at(bars: pd.DataFrame, i: int) -> int:
    """+1 / -1 if candle i closes beyond the prior DONCHIAN_BARS channel, else 0."""
    if i < DONCHIAN_BARS:
        return 0
    win = bars.iloc[i - DONCHIAN_BARS:i]
    c = bars["close"].iloc[i]
    if c > win["high"].max():
        return 1
    if c < win["low"].min():
        return -1
    return 0


def trail_from(close: float, atr: float, side: int) -> float:
    return close - side * TRAIL_ATR * atr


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


def completed_hourly(client, symbol: str, now: datetime) -> pd.DataFrame:
    """Hourly candles whose end has passed; the last candle of a day ends at the session close."""
    f = fetch_5m(client, symbol)
    if f.empty:
        return f
    b = hourly_bars(f)
    ends = []
    for s in b.index:
        close = datetime.combine(s.date(), session_close(s.date()), tzinfo=IST)
        ends.append(min(s + timedelta(minutes=BAR_MINUTES), close))
    b["end"] = ends
    return b[b["end"] <= now - timedelta(seconds=BAR_DELAY)]


def active_contract(client, today: date) -> tuple[str, date] | None:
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
            return f"{BASE}{e.strftime('%d%b%y').upper()}FUT", e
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
    return {"position": None, "pending": None, "last_bar": None, "closed": []}


def save_state(state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        os.replace(tmp, STATE_FILE)
    except OSError as exc:
        log(f"state save failed: {exc!r}")


def open_position(client, state, symbol, side, trail, why) -> None:
    lot = lot_size(client, symbol)
    if lot is None:
        log("entry skipped: lot size unknown")
        return
    qty = LOTS * lot
    px = send(client, symbol, "BUY" if side > 0 else "SELL", qty, why)
    if px is None:
        log("entry failed; staying flat")
        return
    state["position"] = {"side": side, "symbol": symbol, "qty": qty, "entry": px, "trail": trail,
                         "opened": datetime.now(IST).isoformat(timespec="seconds")}
    log(f"OPEN {'LONG' if side > 0 else 'SHORT'} {symbol} @ {px}, trailing stop {trail:.1f} "
        f"({abs(px - trail):.1f} away)")


def close_position(client, state, why) -> float | None:
    p = state["position"]
    px = send(client, p["symbol"], "SELL" if p["side"] > 0 else "BUY", p["qty"], why)
    if px is None:
        log("exit order failed; position kept, will retry")
        return None
    pts = p["side"] * (px - p["entry"])
    pct = pts / p["entry"] * 100
    rs = pts * POINT_VALUE * LOTS
    state["closed"].append({"symbol": p["symbol"], "side": p["side"], "entry": p["entry"], "exit": px,
                            "opened": p["opened"], "closed": datetime.now(IST).isoformat(timespec="seconds"),
                            "pts": pts, "pct": pct, "rupees": rs, "why": why})
    log(f"CLOSE {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']} @ {px} ({why}): {pts:+.1f} pts, "
        f"{pct:+.2f}% gross, about Rs {rs:+,.0f} for {LOTS} lot(s) before charges")
    state["position"] = None
    return px


# =============================================================================
# MAIN LOOP
# =============================================================================

def roll_if_needed(client, state, contract: str) -> None:
    p = state["position"]
    if not p or p["symbol"] == contract:
        return
    old_px = ltp(client, p["symbol"])
    new_px = ltp(client, contract)
    side, trail = p["side"], p["trail"]
    if close_position(client, state, f"roll to {contract}") is None:
        return
    if old_px and new_px:
        trail = trail * new_px / old_px
    open_position(client, state, contract, side, trail, f"roll from {p['symbol']}")


def on_hourly_close(client, state, contract: str, now: datetime) -> None:
    bars = completed_hourly(client, contract, now)
    if len(bars) < DONCHIAN_BARS + ATR_PERIOD:
        log(f"only {len(bars)} hourly candles for {contract}; need {DONCHIAN_BARS + ATR_PERIOD}")
        return
    last = bars.index[-1]
    if state["last_bar"] and pd.Timestamp(state["last_bar"]) >= last:
        return
    atr = atr_series(bars)
    new = bars.index[bars.index > pd.Timestamp(state["last_bar"])] if state["last_bar"] else bars.index[-1:]
    p = state["position"]
    if p and p["symbol"] == contract:
        for t in new:  # missed stop check on any candle since the last one read, then raise the trail
            b = bars.loc[t]
            hit = b["low"] <= p["trail"] if p["side"] > 0 else b["high"] >= p["trail"]
            if hit:
                log(f"candle {t:%d %b %H:%M} traded through the trail {p['trail']:.1f}")
                close_position(client, state, "trailing stop (candle check)")
                break
            p["trail"] = (max(p["trail"], trail_from(b["close"], atr[t], 1)) if p["side"] > 0
                          else min(p["trail"], trail_from(b["close"], atr[t], -1)))
        if state["position"]:
            log(f"candle {last:%d %b %H:%M} close {bars['close'].iloc[-1]:.1f}, ATR {atr.iloc[-1]:.1f}, "
                f"trail now {state['position']['trail']:.1f}")
    i = len(bars) - 1
    sig = signal_at(bars, i)
    if not state["position"] and sig:
        c, a = bars["close"].iloc[i], atr.iloc[i]
        trail = trail_from(c, a, sig)
        end = bars["end"].iloc[i]
        last_of_day = end.time() == session_close(end.date())
        why = (f"{'close above' if sig > 0 else 'close below'} {DONCHIAN_BARS}-candle "
               f"{'high' if sig > 0 else 'low'} at {last:%d %b %H:%M}, close {c:.1f}")
        if last_of_day:
            state["pending"] = {"side": sig, "trail": trail, "why": why}
            log(f"signal on the session's last candle: {why}; entering at the next open")
        else:
            open_position(client, state, contract, sig, trail, why)
    state["last_bar"] = last.isoformat()


def catch_up(client, state, contract: str, now: datetime) -> None:
    """At startup, flat: replay the fetched candles with the rule and take up a trade it still holds.

    Without this a script started late (or restarted) stays flat through a breakout that fired
    while it was down, and a swing system holds for days. The replay runs up to the second-last
    completed candle; the last one is left to on_hourly_close (stop check, trail, new signal).
    A trade taken up this way is entered at the current price (no credit for the missed move),
    with the rule's own trailing stop, and only if that price has not already crossed the stop.
    """
    if not CATCH_UP or state["position"] or state.get("pending"):
        return
    bars = completed_hourly(client, contract, now)
    n = len(bars)
    if n < DONCHIAN_BARS + ATR_PERIOD + 1:
        log(f"catch-up: only {n} hourly candles; skipped")
        return
    a = atr_series(bars).to_numpy()
    o, h, lo, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pos = None
    for i in range(n - 1):                      # candles 0 .. n-2; an entry may fill at candle n-1's open
        if pos:
            side, entry, trail, ei = pos
            if i >= ei and ((lo[i] <= trail) if side > 0 else (h[i] >= trail)):
                pos = None
            elif i >= ei:
                nt = trail_from(c[i], a[i], side)
                pos = (side, entry, max(trail, nt) if side > 0 else min(trail, nt), ei)
        if pos is None:
            sig = signal_at(bars, i)
            if sig:
                pos = (sig, o[i + 1], trail_from(c[i], a[i], sig), i + 1)
    state["last_bar"] = bars.index[n - 2].isoformat()
    if pos is None:
        log("catch-up: the rule is flat now; nothing to take up")
        return
    side, entry, trail, ei = pos
    px = ltp(client, contract)
    if px is None or ((px <= trail) if side > 0 else (px >= trail)):
        log(f"catch-up: rule {'LONG' if side > 0 else 'SHORT'} since {bars.index[ei]:%d %b %H:%M} @ {entry:.1f}, "
            f"but price {px} is past its trail {trail:.1f}; staying flat")
        return
    open_position(client, state, contract, side, trail,
                  f"catch-up: rule {'long' if side > 0 else 'short'} since {bars.index[ei]:%d %b %H:%M} "
                  f"@ {entry:.1f} while the script was not running")


def watch(client, state, until: float) -> None:
    while time.monotonic() < until and not _shutdown:
        p = state["position"]
        if p:
            px = ltp(client, p["symbol"])
            if px is not None and ((p["side"] > 0 and px <= p["trail"]) or (p["side"] < 0 and px >= p["trail"])):
                close_position(client, state, f"trailing stop {p['trail']:.1f} (LTP {px})")
                save_state(state)
        time.sleep(min(STOP_POLL_SECONDS, max(0.0, until - time.monotonic())))


def summary(state) -> None:
    today = str(datetime.now(IST).date())
    done = [t for t in state["closed"] if t["closed"].startswith(today)]
    p = state["position"]
    pos = (f"open {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']} from {p['entry']}, trail {p['trail']:.1f}"
           if p else "flat")
    tot = state["closed"]
    if tot:
        pf_w = sum(t["pct"] - COST_PCT for t in tot if t["pct"] - COST_PCT > 0)
        pf_l = -sum(t["pct"] - COST_PCT for t in tot if t["pct"] - COST_PCT < 0)
        wins = sum(1 for t in tot if t["pct"] - COST_PCT > 0)
        allt = (f"; all trades so far {len(tot)}, win {wins / len(tot) * 100:.0f}%, "
                f"PF {pf_w / pf_l if pf_l else float('inf'):.2f} after {COST_PCT}% cost")
    else:
        allt = ""
    log(f"day summary: {len(done)} closed today, Rs {sum(t['rupees'] for t in done):+,.0f} gross; {pos}{allt}")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    log(f"{STRATEGY_TAG} starting, {'LIVE' if TRADE_LIVE else 'PAPER - no order is sent'}: {BASE} 1h "
        f"{DONCHIAN_BARS}-candle Donchian breakout both sides, trail {TRAIL_ATR:g} x ATR{ATR_PERIOD}, "
        f"{LOTS} lot(s) {PRODUCT}, roll {ROLL_DAYS_BEFORE_EXPIRY} days before expiry")
    state = load_state()
    caught = False
    try:
        while not _shutdown:
            now = datetime.now(IST)
            close_t = session_close(now.date())
            if now.weekday() >= 5:
                log("weekend; nothing to do")
                return 0
            if now.time() < SESSION_OPEN:
                time.sleep(min(60, (datetime.combine(now.date(), SESSION_OPEN, tzinfo=IST) - now).total_seconds() + 1))
                continue
            close_dt = datetime.combine(now.date(), close_t, tzinfo=IST)
            got = active_contract(client, now.date())
            if got is None:
                time.sleep(60)
                continue
            contract, _exp = got
            roll_if_needed(client, state, contract)
            if state.get("pending") and not state["position"] and now < close_dt:
                pe = state.pop("pending")
                open_position(client, state, contract, pe["side"], pe["trail"], pe["why"] + " (next open)")
            if not caught and now < close_dt:
                caught = True
                try:
                    catch_up(client, state, contract, now)
                except Exception as exc:  # noqa: BLE001 - catch-up must never stop the strategy
                    log(f"catch-up failed: {exc!r}")
            try:
                on_hourly_close(client, state, contract, now)
            except Exception as exc:  # noqa: BLE001 - one bad candle must not kill the day
                log(f"hourly step failed: {exc!r}")
            save_state(state)
            if now >= close_dt + timedelta(seconds=BAR_DELAY):
                summary(state)
                log("session closed; done for the day (position, trail and any pending entry are kept)")
                return 0
            # sleep (watching the stop) until the next hourly close or the session close
            m = (now.hour - 9) * 60 + now.minute
            nxt = datetime.combine(now.date(), SESSION_OPEN, tzinfo=IST) + timedelta(
                minutes=(m // BAR_MINUTES + 1) * BAR_MINUTES)
            nxt = min(nxt, close_dt) + timedelta(seconds=BAR_DELAY)
            watch(client, state, time.monotonic() + max(5.0, (nxt - datetime.now(IST)).total_seconds()))
    finally:
        save_state(state)
    log("shut down cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""NATURAL GAS trend-pullback strategy: 4-hour candles, SMA(20) trend, RSI(2) stretch, both sides.

PAPER by default (TRADE_LIVE = False): every entry, exit and roll is logged with the
contract price and nothing is sent. Set TRADE_LIVE = True only after checking the
order quantity with one manual order (see QUANTITY below).

Built 2026-12-06 from the natural gas pullback research
(backtesting/gold_swing/pullback_search.py, config "4h T20 rsi2 x10 rsi60 max20 stop0 LS").

Rule (long; short is the mirror):
    1. Bars: 4-hour candles of the traded MCX futures contract, anchored at the
       09:00 open: 09:00-13:00, 13:00-17:00, 17:00-21:00 and 21:00 to the session
       close (23:30 or 23:55 IST depending on US daylight time). Candles carry
       across days.
    2. Trend: the candle closes above the 20-candle simple average of closes
       (short: below it).
    3. Pullback: RSI(2) of the 4-hour closes (Wilder smoothing) is below 10
       (short: above 90) on that same candle.
    4. Entry: at market as soon as the signal candle completes (the backtest uses
       the next candle's open). A signal on the session's last candle is entered
       at the next session's open.
    5. Exit: at market when a candle closes with RSI(2) above 60 (short: below 40),
       or when 20 candles have completed since the entry candle, whichever is
       first (the entry candle counts as candle 1). An exit due on the session's
       last candle is done at the next session's open. NO stop loss and no
       target: the backtest's ATR stops (2-4 ATR) all made it worse.
    6. One position at a time; a new entry is checked from the candle after an
       exit's candle. Positions are held overnight (NRML).
    7. Roll: ROLL_DAYS_BEFORE_EXPIRY calendar days before the contract's expiry
       the strategy moves to the next contract. An open position is closed and
       reopened the same way in the new contract; the candle count carries over.

Backtest, MCX NATURALGAS futures 2016-04..2026-12, back-adjusted 4h candles, fills at
candle opens, cost 0.025% of price a round trip, P&L in percent of price:

                         trades  per week  win%   PF
    2016-2026              176     0.35     70   2.08   9 of 11 years > 0 (2020, 2021 PF ~0.8)
    2016-2023 (chosen)                      71   1.99
    2024-2026 (checked)                     67   2.23
    with 0.1% extra slippage a trade        --   1.88

    Worst trade -10% of price; deepest drawdown 16% of price against a 118% total;
    longest losing run 4. About one trade every three weeks, far short of 3-4 a week.
    The same rule, unchanged, also works on SILVER (PF 1.70) but fails on GOLD and
    CRUDE (PF 0.7). A looser RSI(2) < 15 / > 85 gives ~0.7 trades a week at PF ~1.55.

Risk, one NATGASMINI lot (250 mmBtu, Rs 250 per Rs 1 move): with no stop, the
worst backtest trade (-10%) at Rs 330 is about Rs 8,300 a lot; a bigger loss is
possible. NATURALGAS (1250 mmBtu) is five times that.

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

import numpy as np
import pandas as pd
from openalgo import api

# =============================================================================
# CONFIGURATION  (per-strategy env vars do not exist in the host - edit here)
# =============================================================================

STRATEGY_TAG = "NATGAS_PULLBACK_4H"
BASE = "NATGASMINI"                 # NATGASMINI (250 mmBtu) by default; NATURALGAS is 1250 mmBtu
EXCHANGE = "MCX"
PRODUCT = "NRML"                    # positions are held overnight
TRADE_LIVE = False                  # PAPER until the user switches this on
LOTS = 1
# QUANTITY sent = LOTS x the contract's lotsize from the broker master. Confirm with
# one manual order that this is what the broker expects before setting TRADE_LIVE = True.
POINT_VALUE = 250.0                 # rupees per Rs 1 move, per lot (NATGASMINI 250, NATURALGAS 1250)

TREND_SMA = 20                      # trend filter, 4h closes
RSI_PERIOD = 2
RSI_ENTRY = 10.0                    # long below this, short above 100 - this
RSI_EXIT = 60.0                     # long exits above this, short below 100 - this
MAX_CANDLES = 20                    # time exit, candles held including the entry candle
CATCH_UP = True                     # at startup, flat: take up a trade the rule opened while the script was down
BAR_MINUTES = 240
HISTORY_DAYS = 25                   # calendar days of 5m bars fetched to build the 4h candles
ROLL_DAYS_BEFORE_EXPIRY = 3         # move to the next contract this many days before expiry
COST_PCT = 0.025                    # backtest cost, percent of price a round trip (for the summary)

SESSION_OPEN = dtime(9, 0)
BAR_DELAY = 20                      # seconds after a candle close before reading it
HISTORY_PACE = 0.6

IST = ZoneInfo("Asia/Kolkata")
NYC = ZoneInfo("America/New_York")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "natgas_pullback_4h.json"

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
# PURE LOGIC  (shared with backtesting/gold_swing/check_natgas_logic.py)
# =============================================================================

def candles_4h(frame: pd.DataFrame) -> pd.DataFrame:
    """4-hour candles anchored at 09:00 IST from 5m (or 1m) bars; index = candle start."""
    m = (frame.index.hour - 9) * 60 + frame.index.minute
    frame = frame[m >= 0]
    m = m[m >= 0]
    start = (pd.Series(frame.index.normalize(), index=frame.index)
             + pd.to_timedelta((m // BAR_MINUTES) * BAR_MINUTES + 540, "min"))
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return frame.groupby(start.to_numpy()).agg(agg).sort_index()


def indicators(close: pd.Series) -> pd.DataFrame:
    """SMA(TREND_SMA) and Wilder RSI(RSI_PERIOD) of the closes (same maths as the backtest)."""
    c = close.to_numpy(float)
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = (100 - 100 / (1 + up / dn)).to_numpy()
    sma = close.rolling(TREND_SMA).mean().to_numpy()
    return pd.DataFrame({"close": c, "sma": sma, "rsi": rsi}, index=close.index)


def entry_signal(close: float, sma: float, rsi: float) -> int:
    """+1 long / -1 short / 0 for one completed candle."""
    if np.isnan(sma) or np.isnan(rsi):
        return 0
    if close > sma and rsi < RSI_ENTRY:
        return 1
    if close < sma and rsi > 100 - RSI_ENTRY:
        return -1
    return 0


def exit_signal(side: int, rsi: float, held: int) -> str | None:
    """Reason to exit after a completed candle, or None. held counts the entry candle as 1."""
    if side > 0 and rsi > RSI_EXIT:
        return f"RSI({RSI_PERIOD}) {rsi:.0f} above {RSI_EXIT:g}"
    if side < 0 and rsi < 100 - RSI_EXIT:
        return f"RSI({RSI_PERIOD}) {rsi:.0f} below {100 - RSI_EXIT:g}"
    if held >= MAX_CANDLES:
        return f"{MAX_CANDLES} candles held"
    return None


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


def completed_candles(client, symbol: str, now: datetime) -> pd.DataFrame:
    """4h candles whose end has passed; the last candle of a day ends at the session close."""
    f = fetch_5m(client, symbol)
    if f.empty:
        return f
    b = candles_4h(f)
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
    return {"position": None, "pending": None, "last_bar": None, "closed": []}


def save_state(state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        os.replace(tmp, STATE_FILE)
    except OSError as exc:
        log(f"state save failed: {exc!r}")


def candle_start(t: datetime) -> pd.Timestamp:
    """Start of the 4h candle that contains time t (IST)."""
    m = max(0, (t.hour - 9) * 60 + t.minute)
    return pd.Timestamp(datetime.combine(t.date(), SESSION_OPEN, tzinfo=IST)
                        + timedelta(minutes=(m // BAR_MINUTES) * BAR_MINUTES))


def open_position(client, state, symbol, side, why, entry_bar=None) -> None:
    lot = lot_size(client, symbol)
    if lot is None:
        log("entry skipped: lot size unknown")
        return
    qty = LOTS * lot
    px = send(client, symbol, "BUY" if side > 0 else "SELL", qty, why)
    if px is None:
        log("entry failed; staying flat")
        return
    now = datetime.now(IST)
    state["position"] = {"side": side, "symbol": symbol, "qty": qty, "entry": px,
                         "entry_bar": (entry_bar or candle_start(now).isoformat()),
                         "opened": now.isoformat(timespec="seconds")}
    log(f"OPEN {'LONG' if side > 0 else 'SHORT'} {symbol} @ {px} (no stop; exit on RSI or "
        f"after {MAX_CANDLES} candles)")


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
    log(f"CLOSE {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']} @ {px} ({why}): {pts:+.2f} pts, "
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
    side, entry_bar, old = p["side"], p["entry_bar"], p["symbol"]
    if close_position(client, state, f"roll to {contract}") is None:
        return
    open_position(client, state, contract, side, f"roll from {old}", entry_bar=entry_bar)


def do_pending(client, state, contract: str) -> None:
    pe = state.get("pending")
    if not pe:
        return
    if pe["type"] == "exit" and state["position"]:
        if close_position(client, state, pe["why"] + " (next open)") is not None:
            state["pending"] = None
    elif pe["type"] == "entry" and not state["position"]:
        open_position(client, state, contract, pe["side"], pe["why"] + " (next open)")
        state["pending"] = None
    else:
        state["pending"] = None


def on_candle_close(client, state, contract: str, now: datetime) -> None:
    bars = completed_candles(client, contract, now)
    if len(bars) < TREND_SMA + 5:
        log(f"only {len(bars)} 4h candles for {contract}; need {TREND_SMA + 5}")
        return
    last = bars.index[-1]
    if state["last_bar"] and pd.Timestamp(state["last_bar"]) >= last:
        return
    ind = indicators(bars["close"])
    new = bars.index[bars.index > pd.Timestamp(state["last_bar"])] if state["last_bar"] else bars.index[-1:]
    last_of_day = bars["end"].iloc[-1].time() == session_close(bars["end"].iloc[-1].date())
    exited_on = None
    p = state["position"]
    if p and p["symbol"] == contract and not state.get("pending"):
        for t in new:
            held = int(((bars.index >= pd.Timestamp(p["entry_bar"])) & (bars.index <= t)).sum())
            why = exit_signal(p["side"], ind.at[t, "rsi"], held)
            log(f"candle {t:%d %b %H:%M} close {ind.at[t, 'close']:.2f}, RSI{RSI_PERIOD} {ind.at[t, 'rsi']:.0f}, "
                f"candles held {held}")
            if why is None:
                continue
            why = f"{why} at {t:%d %b %H:%M}"
            if t != last:
                log(f"exit was due on an earlier candle ({why}); exiting now")
                close_position(client, state, why + " (late)")
            elif last_of_day:
                state["pending"] = {"type": "exit", "why": why}
                log(f"exit due on the session's last candle: {why}; exiting at the next open")
            else:
                close_position(client, state, why)
            exited_on = t
            break
    if not state["position"] and not state.get("pending") and exited_on != last:
        r = ind.iloc[-1]
        sig = entry_signal(r["close"], r["sma"], r["rsi"])
        log(f"candle {last:%d %b %H:%M} close {r['close']:.2f}, SMA{TREND_SMA} {r['sma']:.2f}, "
            f"RSI{RSI_PERIOD} {r['rsi']:.0f}: {('LONG' if sig > 0 else 'SHORT') if sig else 'no'} signal")
        if sig:
            why = (f"{'close above' if sig > 0 else 'close below'} SMA{TREND_SMA} with RSI{RSI_PERIOD} "
                   f"{r['rsi']:.0f} at {last:%d %b %H:%M}, close {r['close']:.2f}")
            if last_of_day:
                state["pending"] = {"type": "entry", "side": sig, "why": why}
                log(f"signal on the session's last candle: {why}; entering at the next open")
            else:
                open_position(client, state, contract, sig, why)
    state["last_bar"] = last.isoformat()


def catch_up(client, state, contract: str, now: datetime) -> None:
    """At startup, flat: replay the fetched 4h candles with the rule and take up a trade it still holds.

    Decisions at a candle's close fill at the next candle's open, as live. The replay runs over
    candles 0 .. n-2 (a decision on n-2 is applied at n-1's open); candle n-1 is left to
    on_candle_close. A trade taken up is entered at the current price (no credit for the missed
    move) and keeps the rule's entry candle, so the MAX_CANDLES time exit stays where the rule has it.
    """
    if not CATCH_UP or state["position"] or state.get("pending"):
        return
    bars = completed_candles(client, contract, now)
    n = len(bars)
    if n < TREND_SMA + 6:
        log(f"catch-up: only {n} 4h candles; skipped")
        return
    ind = indicators(bars["close"])
    pos, pend = None, None
    for i in range(n - 1):
        if pend is not None:                      # fill at this candle's open
            pos = {"side": pend, "ei": i} if pend else None
            pend = None
        r = ind.iloc[i]
        if pos is not None:
            if exit_signal(pos["side"], r["rsi"], i - pos["ei"] + 1):
                pend = 0
            continue
        sig = entry_signal(r["close"], r["sma"], r["rsi"])
        if sig:
            pend = sig
    if pend is not None:                          # decision on candle n-2, filled at n-1's open
        pos = {"side": pend, "ei": n - 1} if pend else None
    state["last_bar"] = bars.index[n - 2].isoformat()
    if pos is None:
        log("catch-up: the rule is flat now; nothing to take up")
        return
    held = n - pos["ei"]
    if held >= MAX_CANDLES:
        log(f"catch-up: rule trade from {bars.index[pos['ei']]:%d %b %H:%M} is at its {MAX_CANDLES}-candle limit; staying flat")
        return
    open_position(client, state, contract, pos["side"],
                  f"catch-up: rule {'long' if pos['side'] > 0 else 'short'} since {bars.index[pos['ei']]:%d %b %H:%M} "
                  f"while the script was not running",
                  entry_bar=bars.index[pos["ei"]].isoformat())


def summary(state) -> None:
    today = str(datetime.now(IST).date())
    done = [t for t in state["closed"] if t["closed"].startswith(today)]
    p = state["position"]
    pos = (f"open {'LONG' if p['side'] > 0 else 'SHORT'} {p['symbol']} from {p['entry']} (entry candle "
           f"{p['entry_bar'][:16]})" if p else "flat")
    if state.get("pending"):
        pos += f"; pending {state['pending']['type']} at the next open"
    tot = state["closed"]
    if tot:
        net = [t["pct"] - COST_PCT for t in tot]
        pf_w = sum(x for x in net if x > 0)
        pf_l = -sum(x for x in net if x < 0)
        allt = (f"; all trades so far {len(tot)}, win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
                f"PF {pf_w / pf_l if pf_l else float('inf'):.2f} after {COST_PCT}% cost (roll legs count)")
    else:
        allt = ""
    log(f"day summary: {len(done)} closed today, Rs {sum(t['rupees'] for t in done):+,.0f} gross; {pos}{allt}")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    log(f"{STRATEGY_TAG} starting, {'LIVE' if TRADE_LIVE else 'PAPER - no order is sent'}: {BASE} 4h "
        f"SMA{TREND_SMA} trend + RSI{RSI_PERIOD} < {RSI_ENTRY:g} / > {100 - RSI_ENTRY:g} pullback both sides, "
        f"exit RSI {RSI_EXIT:g} / {100 - RSI_EXIT:g} or {MAX_CANDLES} candles, no stop, {LOTS} lot(s) {PRODUCT}, "
        f"roll {ROLL_DAYS_BEFORE_EXPIRY} days before expiry")
    state = load_state()
    state.setdefault("pending", None)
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
            if now < close_dt:
                roll_if_needed(client, state, contract)
                do_pending(client, state, contract)
                if not caught:
                    caught = True
                    try:
                        catch_up(client, state, contract, now)
                    except Exception as exc:  # noqa: BLE001 - catch-up must never stop the strategy
                        log(f"catch-up failed: {exc!r}")
            try:
                on_candle_close(client, state, contract, now)
            except Exception as exc:  # noqa: BLE001 - one bad candle must not kill the day
                log(f"candle step failed: {exc!r}")
            save_state(state)
            if now >= close_dt + timedelta(seconds=BAR_DELAY):
                summary(state)
                log("session closed; done for the day (position and any pending order are kept)")
                return 0
            # sleep until the next 4h candle close or the session close
            m = (now.hour - 9) * 60 + now.minute
            nxt = datetime.combine(now.date(), SESSION_OPEN, tzinfo=IST) + timedelta(
                minutes=(m // BAR_MINUTES + 1) * BAR_MINUTES)
            nxt = min(nxt, close_dt) + timedelta(seconds=BAR_DELAY)
            end = time.monotonic() + max(5.0, (nxt - datetime.now(IST)).total_seconds())
            while time.monotonic() < end and not _shutdown:
                time.sleep(min(30.0, max(0.0, end - time.monotonic())))
    finally:
        save_state(state)
    log("shut down cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())

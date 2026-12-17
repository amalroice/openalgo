"""NIFTY intraday short ATM straddle sold at 10:00 on the 09:20 VIX expected range.

PAPER until January 2027 (user, 2026-12-08): DRY_RUN = True. The live order path below is built and
wired in, but with DRY_RUN on nothing is sent - every order is resolved and logged as "DRY_RUN ...".
Set DRY_RUN = False (host copy and strategies/examples copy) to trade it live.

Rule (user, 2026-12-06):
    1. At 09:20 (the 09:15 candle has closed): E = today's 09:15 NIFTY open x India VIX / 100 / sqrt(252),
       the VIX-implied 1-sd day move. Range = open +/- RANGE_E x E.
    2. At 10:00 (moved from 09:20 on 2026-12-16, user) sell 1 lot ATM CE + 1 lot ATM PE, nearest weekly
       expiry (today's own expiry included). No trade if NIFTY already left the range before 10:00.
       The range and the day filter stay the 09:20 ones: that is what the 10:00 backtest used.
    3. Exit both legs when the FIRST of these happens:
         a. NIFTY trades outside the range (index LTP polled every POLL_SECONDS),
         b. the combined LTP of the two legs at a 5m candle close is >= (1 + PREMIUM_STOP) x the
            combined LTP at entry,
         c. 15:15.
    No VIX filter. Day filter (added 2026-12-06 after the October 2026 losses), skip the day when
         - yesterday's NIFTY high-low range > SKIP_PREV_RANGE_E x today's E (volatility clusters), or
         - today's 09:15-09:20 candle high-low > SKIP_FIRST_BAR_E x E (an active day from the open).

Live order path (built 2026-12-08, used only when DRY_RUN = False):
    - Before the entry: live guard (strategies/scripts/live_guard.py, tracker name LIVE_GUARD_NAME),
      analyzer-mode check, and a margin check. The broker's margin for the two short legs
      (/api/v1/margin) must be covered by cash + collateral x MARGIN_BUFFER, or no trade today.
    - Entry: SELL CE at market, then SELL PE at market (MIS). If the second leg does not fill, the
      first is bought straight back: the script never keeps a one-legged short.
    - Backstop: a resting SL BUY on each leg at BACKSTOP_MULT x its fill. It only matters if this
      script dies with the position open; the strategy's own stops normally act first. If a backstop
      fills while the script runs, the other leg is bought back at once.
    - Exit: cancel the leg's backstop and confirm it is gone (no double buy), then BUY at market.
      A failed buy is retried every EXIT_RETRY_SECONDS until it fills or the broker shows the leg flat.
    - Legs closed by hand at the broker are noticed (position book every OUTSIDE_CHECK_SECONDS) and
      the remaining leg is bought back.
    - P&L uses the broker's average fill prices; a missing fill falls back to the bid / ask.

09:20 SHADOW (2026-12-16; from 2026-12-10 to 12-15 it was the 10:00 entry that ran as the shadow): a
second, logging-only straddle sold at SHADOW_ENTRY_AT under the same rules, to keep comparing the old 09:20
entry with 10:00 on real bid/ask. It never sends an order, whatever DRY_RUN says. Its log lines start
"[shadow 09:20]", its trades are under "shadow_0920" in the state file and its quotes go to
vix_straddle_shadow0920_quotes.csv, so the live tracker never counts it. Modelled 2016-10..2026-12-15
(backtesting/vix_straddle/start_time.py): 10:00 PF 1.70 Rs 5.96L DD -24k, 09:20 PF 1.38 Rs 4.16L DD -37k;
last 2 years PF 2.34 vs 1.71.

STRANGLE (2026-12-17, user; logging only, to compare with the straddle after the market): the mean of the
09:45, 09:50 and 09:55 VIX 5m closes gives E, range = centre +/- E, and at 10:00 the CE and PE at the round
100 strikes nearest the two range ends are "sold". Two versions, centre = the 09:15 open ("open") and
centre = NIFTY at 10:00 ("spot"). Same day filter and exits as the straddle (own range, premium +25%, 15:15).
It runs in its own thread with its own client, and keeps its trades in vix_strangle_shadow.json, so it can
neither delay the straddle's stops nor be counted by the live tracker. It never sends an order. Modelled last
2 years: straddle PF 2.28, strangle 1.13 (open) / 1.21 (spot); backtesting/vix_straddle/strangle_vs_straddle.py.
Daily comparison: backtesting/vix_straddle/compare_daily.py.

CUT (2026-12-17, user; logging only, from 2026-12-18): a paper copy of the straddle, opened at the straddle's
own entry prices, that buys back the losing leg (CE if NIFTY rose, PE if it fell) when NIFTY is CUT_MOVE_E x E
or more from the strike at a 5m candle close, and keeps the winning leg alone. Once a day, not after
CUT_LATEST. Same range stop and 15:15; the premium stop counts the cut leg at its LTP when it was cut. Own
thread, own client, own file vix_cut_shadow.json; it never sends an order. Modelled 10 years / last 2:
PF 1.95 / 2.36 vs the straddle's 1.67 / 2.28, not a proven edge (t 1.38 / -0.28);
backtesting/vix_straddle/straddle_adjust_check.py.

PAPER fills are the real book: sell at the BID on entry, buy back at the ASK on exit, so the logged P&L
carries the real spread. Each 5 minutes while open the real CE / PE bid, ask and LTP go to
strategies/state/vix_straddle_quotes.csv, so the backtest's modelled premiums can be checked.

Why paper first: there is no option history, so the backtest (backtesting/vix_straddle/straddle_bt.py,
2024-12..2026-12, 1 lot) priced the options with Black-Scholes at IV = India VIX, and the result
depends on that model:
    trading-time clock    range 1.0 E + premium 25%: PF 1.35, Rs +1.35L, win 62%, maxDD about -38k
    calendar clock        same rule:                 PF 0.15, Rs -5.5L
    IV x 0.9 / x 1.1      flips the sign
Most of the modelled profit came from expiry days. Only real fills can settle it.
Day filter, same model (trading clock), found on 2024-12..2026-12, checked on 2016-10..2024-11:
                              2016-10..2024-11           2024-12..2026-12           2026
    no filter                 PF 1.07  Rs +0.90L  DD -141k   PF 1.35  Rs +1.35L  DD -38k   PF 1.13  Rs +27k
    with the day filter       PF 1.30  Rs +2.61L  DD  -37k   PF 1.79  Rs +1.66L  DD -17k   PF 1.78  Rs +66k
    better in every year 2016-2026 (about 1 day in 3 skipped); October 2026 still loses (-10.6k vs -26.9k).

Note on logging: the strategy host captures stdout to log/strategies/, so print() is the logging
channel here (host contract).
"""

from __future__ import annotations

import csv
import json
import os
import signal
import sys
import threading
import time
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from live_guard import live_blocked
from openalgo import api

# =============================================================================
# CONFIGURATION  (per-strategy env vars do not exist in the host - edit here)
# =============================================================================

STRATEGY_TAG = "NIFTY_VIX_RANGE_STRADDLE"
LIVE_GUARD_NAME = "VIX straddle"    # name in the live tracker / live_guard.json
UNDERLYING = "NIFTY"
INDEX_EXCHANGE = "NSE_INDEX"
FO_EXCHANGE = "NFO"

DRY_RUN = False                     # live order path on from 2026-12-10, sandbox only (user); PAPER 12-07..12-09; True logs orders and sends nothing
I_UNDERSTAND_THIS_IS_LIVE = False   # SANDBOX-LIVE 2026-12-10..12-31 (user): orders sent, but only while OpenAlgo is in analyzer mode; True again for real money in Jan 2027
PRODUCT = "MIS"
LOTS = 1

RANGE_E = 1.0                       # range stop: NIFTY outside open +/- RANGE_E x E
PREMIUM_STOP = 0.25                 # premium stop: combined LTP >= (1 + this) x entry combined LTP
SKIP_PREV_RANGE_E = 1.6             # skip the day if yesterday's high-low > this x today's E
SKIP_FIRST_BAR_E = 0.4              # skip the day if the 09:15 candle's high-low > this x E
RANGE_AT = dtime(9, 20)             # VIX read here sets E, the range and the day filter
ENTRY_AT = dtime(10, 0)             # entry (2026-12-16, user; was 09:20)
LATEST_ENTRY = dtime(10, 5)         # started later than this: no trade today (the backtest enters at 10:00)
SHADOW_ENTRY_AT = dtime(9, 20)      # logging-only shadow straddle entry; never sends orders
SHADOW_LATEST_ENTRY = dtime(9, 25)  # the shadow is not opened after this
SHADOW_TAG = f"[shadow {SHADOW_ENTRY_AT:%H:%M}]"
SHADOW_KEY = "shadow_0920"          # state key; "shadow" holds the 10:00 shadow trades of 2026-12-10..15
SQUARE_OFF = dtime(15, 15)
BAR_MINUTES = 5
BAR_DELAY = 8                       # seconds after a candle closes before acting on it
POLL_SECONDS = 2
END_OF_DAY = dtime(15, 20)

# live order handling
MARGIN_BUFFER = 1.05                # cash + collateral must cover the broker margin x this
CASH_SHARE_WARN = 0.5               # warn when cash is below this share of the margin (50% cash rule)
BACKSTOP_MULT = 2.5                 # resting SL BUY per leg at this x its fill price
BACKSTOP_LIMIT_SLIP = 0.05          # SL limit price this fraction above the trigger
TICK = 0.05
EXIT_RETRY_SECONDS = 20
ORDER_POLL_TRIES = 10
ORDER_POLL_SECONDS = 1.0
CANCEL_CONFIRM_TRIES = 6
CANCEL_CONFIRM_SECONDS = 0.5
OUTSIDE_CHECK_SECONDS = 30          # position book check for legs closed by hand / by a backstop
OUTSIDE_RECHECK_SECONDS = 2.0

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "vix_straddle.json"
QUOTES_FILE = STATE_DIR / "vix_straddle_quotes.csv"
SHADOW_QUOTES_FILE = STATE_DIR / "vix_straddle_shadow0920_quotes.csv"
STRANGLE_FILE = STATE_DIR / "vix_strangle_shadow.json"
STRANGLE_VIX_BARS = (dtime(9, 45), dtime(9, 50), dtime(9, 55))   # closes averaged for the strangle's E
STRANGLE_STEP = 100                 # round strikes only
STRANGLE_POLL_SECONDS = 5
STRANGLE_RETRY_SECONDS = 20         # data not there yet: try again until LATEST_ENTRY
CUT_FILE = STATE_DIR / "vix_cut_shadow.json"
CUT_MOVE_E = 0.5                    # cut the losing leg when NIFTY is this x E from the strike at a 5m close
CUT_LATEST = dtime(14, 45)          # no cut on a candle closing after this
CUT_ADOPT_SECONDS = 30              # copy the straddle this long after its entry, when both fills are in
CUT_GIVE_UP = dtime(10, 10)         # no straddle by then: nothing to copy today
LEGS = ("ce", "pe")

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
    host = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
    return api(api_key=key, host=host)


def ok(resp) -> bool:
    return isinstance(resp, dict) and resp.get("status") == "success"


def at(day: date, t: dtime) -> datetime:
    return datetime.combine(day, t, tzinfo=IST)


def mode() -> str:
    return "DRY" if DRY_RUN else "LIVE"


# =============================================================================
# PURE LOGIC
# =============================================================================

def expected_move(day_open: float, vix: float) -> float:
    """VIX-implied 1-sd day move in index points."""
    return day_open * vix / 100 / 252 ** 0.5


def skip_reason(prev_range: float, first_bar: float, e: float) -> str | None:
    """Why the day filter skips today, or None to trade."""
    if prev_range > SKIP_PREV_RANGE_E * e:
        return f"yesterday's range {prev_range:.0f} pts > {SKIP_PREV_RANGE_E:g} x E ({SKIP_PREV_RANGE_E * e:.0f})"
    if first_bar > SKIP_FIRST_BAR_E * e:
        return f"09:15 candle {first_bar:.0f} pts > {SKIP_FIRST_BAR_E:g} x E ({SKIP_FIRST_BAR_E * e:.0f})"
    return None


def range_broken(spot: float, lo: float, hi: float) -> bool:
    return spot <= lo or spot >= hi


def premium_stop_hit(combined_now: float, combined_entry: float) -> bool:
    return combined_now >= (1 + PREMIUM_STOP) * combined_entry


def round_tick(value: float) -> float:
    return round(max(TICK, int(round(value / TICK, 6)) * TICK), 2)


def margin_verdict(required: float | None, cash: float | None, collateral: float | None) -> tuple[bool, str]:
    """(enough margin, text). Cash + collateral must cover required x MARGIN_BUFFER."""
    if required is None or cash is None:
        return False, f"margin unknown (required {required}, cash {cash}, collateral {collateral})"
    have = cash + (collateral or 0.0)
    need = required * MARGIN_BUFFER
    text = (f"margin needed Rs {required:,.0f} (x{MARGIN_BUFFER:g} = {need:,.0f}), "
            f"have Rs {have:,.0f} (cash {cash:,.0f} + collateral {collateral or 0:,.0f})")
    if have < need:
        return False, text
    if cash < CASH_SHARE_WARN * required:
        text += f"; WARNING cash is below {CASH_SHARE_WARN:.0%} of the margin, the broker may reject"
    return True, text


# =============================================================================
# MARKET DATA
# =============================================================================

def quote(client, symbol: str, exchange: str) -> dict:
    try:
        q = client.quotes(symbol=symbol, exchange=exchange)
    except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
        log(f"quote {symbol} raised {exc!r}")
        return {}
    return (q.get("data") or {}) if ok(q) else {}


def day_context(client, today: date) -> dict | None:
    """Today's 09:15 open and 09:15 candle range, and the previous session's high-low, from 5m history."""
    try:
        res = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE, interval="5m",
                             start_date=str(today - timedelta(days=10)), end_date=str(today))
    except Exception as exc:  # noqa: BLE001
        log(f"history raised {exc!r}")
        return None
    if not isinstance(res, pd.DataFrame) or res.empty:
        log("history: no bars")
        return None
    res = res[~res.index.duplicated(keep="last")].sort_index()
    res.index = pd.to_datetime(res.index)
    res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
    mins = res.index.hour * 60 + res.index.minute
    res = res[(mins >= 555) & (mins <= 925)]                       # 09:15..15:25 candles
    now_bars = res[res.index.date == today]
    prev = res[res.index.date < today]
    if now_bars.empty or now_bars.index[0].strftime("%H:%M") != "09:15" or prev.empty:
        log(f"history: missing today's 09:15 candle or the previous session ({len(now_bars)} / {len(prev)} bars)")
        return None
    last = prev[prev.index.date == prev.index[-1].date()]
    first = now_bars.iloc[0]
    return {"open": float(first["open"]), "first_bar": float(first["high"] - first["low"]),
            "prev_range": float(last["high"].max() - last["low"].min()), "prev_day": str(last.index[-1].date())}


def book(client, symbol: str) -> dict:
    """Top of book for an NFO symbol: bid, ask, ltp (None when unknown)."""
    try:
        d = client.depth(symbol=symbol, exchange=FO_EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"depth {symbol} raised {exc!r}")
        return {}
    if not ok(d):
        return {}
    data = d.get("data") or {}
    b = (data.get("bids") or [{}])[0]
    a = (data.get("asks") or [{}])[0]
    return {"bid": float(b.get("price") or 0) or None, "ask": float(a.get("price") or 0) or None,
            "ltp": float(data.get("ltp") or 0) or None}


def nearest_expiry(client, today: date) -> str | None:
    """Nearest weekly option expiry ON or after today, as 'DDMMMYY'."""
    try:
        e = client.expiry(symbol=UNDERLYING, exchange=FO_EXCHANGE, instrumenttype="options")
    except Exception as exc:  # noqa: BLE001
        log(f"expiry lookup raised {exc!r}")
        return None
    if not ok(e) or not e.get("data"):
        log(f"expiry lookup failed: {e}")
        return None
    dated = []
    for dashed in e["data"]:
        try:
            dated.append((datetime.strptime(dashed, "%d-%b-%y").date(), dashed))
        except (TypeError, ValueError):
            continue
    for day, dashed in sorted(dated):
        if day >= today:
            return dashed.replace("-", "").upper()
    return None


def atm_legs(client, expiry: str) -> dict | None:
    """{'CE': {...}, 'PE': {...}} ATM symbols and lot size, or None."""
    legs = {}
    for opt in ("CE", "PE"):
        try:
            r = client.optionsymbol(underlying=UNDERLYING, exchange=INDEX_EXCHANGE, expiry_date=expiry,
                                    offset="ATM", option_type=opt)
        except Exception as exc:  # noqa: BLE001
            log(f"optionsymbol {opt} raised {exc!r}")
            return None
        if not ok(r) or not r.get("symbol"):
            log(f"optionsymbol {opt} failed: {r}")
            return None
        legs[opt] = {"symbol": r["symbol"], "lotsize": int(r.get("lotsize") or 0)}
    return legs


def log_quotes(stamp: datetime, spot: float | None, ce: dict, pe: dict, why: str, path: Path | None = None) -> None:
    path = path or QUOTES_FILE
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "event", "spot", "ce_bid", "ce_ask", "ce_ltp", "pe_bid", "pe_ask", "pe_ltp"])
            w.writerow([stamp.isoformat(timespec="seconds"), why, spot, ce.get("bid"), ce.get("ask"),
                        ce.get("ltp"), pe.get("bid"), pe.get("ask"), pe.get("ltp")])
    except OSError as exc:
        log(f"quotes CSV write failed: {exc!r}")


# =============================================================================
# ACCOUNT CHECKS
# =============================================================================

def assert_live_allowed(client) -> bool:
    st = None
    for attempt in range(1, 4):
        try:
            st = client.analyzerstatus()
        except Exception as exc:  # noqa: BLE001
            log(f"analyzer status raised {exc!r} (attempt {attempt}/3)")
            st = None
        if ok(st):
            break
        if attempt < 3:
            time.sleep(2)
    if not ok(st):
        log(f"cannot read analyzer status, refusing to trade: {st}")
        return False
    if bool((st.get("data") or {}).get("analyze_mode")):
        return True
    if I_UNDERSTAND_THIS_IS_LIVE:
        log("WARNING: analyzer mode is OFF and live trading was acknowledged")
        return True
    log("analyzer mode is OFF and I_UNDERSTAND_THIS_IS_LIVE is False; not trading")
    return False


def margin_check(client, legs: dict, qty: int) -> tuple[bool, str]:
    """Broker margin for selling both legs against cash + collateral."""
    positions = [{"symbol": legs[o]["symbol"], "exchange": FO_EXCHANGE, "action": "SELL", "product": PRODUCT,
                  "pricetype": "MARKET", "quantity": str(qty)} for o in ("CE", "PE")]
    required = cash = collateral = None
    try:
        m = client.margin(positions=positions)
        if ok(m):
            required = float((m.get("data") or {}).get("total_margin_required") or 0) or None
        else:
            log(f"margin API failed: {m}")
    except Exception as exc:  # noqa: BLE001
        log(f"margin API raised {exc!r}")
    try:
        f = client.funds()
        if ok(f):
            data = f.get("data") or {}
            cash = float(data.get("availablecash") or 0)
            collateral = float(data.get("collateral") or 0)
        else:
            log(f"funds API failed: {f}")
    except Exception as exc:  # noqa: BLE001
        log(f"funds API raised {exc!r}")
    return margin_verdict(required, cash, collateral)


def apply_live_guard() -> None:
    """The shared live-trading stop rule, checked only while flat, just before an entry."""
    global DRY_RUN
    if not DRY_RUN and live_blocked(LIVE_GUARD_NAME, log):
        DRY_RUN = True
        log("live guard: DRY_RUN is now on; no real orders from here")


# =============================================================================
# ORDERS
# =============================================================================

def order_status(client, order_id: str) -> tuple[str, float | None]:
    try:
        r = client.orderstatus(order_id=order_id, strategy=STRATEGY_TAG)
    except Exception as exc:  # noqa: BLE001
        log(f"orderstatus raised {exc!r} for {order_id}")
        return "", None
    if not ok(r):
        return "", None
    data = r.get("data") or {}
    status = str(data.get("order_status") or data.get("status") or "").lower()
    try:
        price = float(data.get("average_price") or 0) or None
    except (TypeError, ValueError):
        price = None
    return status, price


def settle_order(client, order_id: str) -> tuple[str, float | None]:
    """Read a market order to complete / rejected / cancelled / unknown."""
    def terminal(status, price):
        if "complete" in status:
            return "complete", price
        if "reject" in status:
            return "rejected", None
        if "cancel" in status:
            return "cancelled", None
        return None

    for attempt in range(ORDER_POLL_TRIES):
        if attempt:
            time.sleep(ORDER_POLL_SECONDS)
        done = terminal(*order_status(client, order_id))
        if done:
            return done
    try:
        client.cancelorder(order_id=order_id, strategy=STRATEGY_TAG)
    except Exception as exc:  # noqa: BLE001
        log(f"cancel of unsettled order {order_id} raised {exc!r}")
    return terminal(*order_status(client, order_id)) or ("unknown", None)


def market_order(client, symbol: str, action: str, quantity: int) -> tuple[str, float | None]:
    """Send a market order and read it to a final state. DRY_RUN only logs it."""
    if DRY_RUN:
        log(f"DRY_RUN {action} {quantity} {symbol} MARKET {PRODUCT}")
        return "complete", None
    try:
        r = client.placeorder(strategy=STRATEGY_TAG, symbol=symbol, action=action,
                              exchange=FO_EXCHANGE, price_type="MARKET",
                              product=PRODUCT, quantity=quantity)
    except Exception as exc:  # noqa: BLE001
        log(f"order RAISED {action} {quantity} {symbol}: {exc!r}")
        return "unknown", None
    if not ok(r):
        log(f"order REJECTED {action} {quantity} {symbol}: {r}")
        return "rejected", None
    order_id = str(r.get("orderid") or "")
    if not order_id:
        log(f"order {action} {quantity} {symbol} returned no order id: {r}")
        return "unknown", None
    status, price = settle_order(client, order_id)
    fill = f" at {price:.2f}" if price else ""
    log(f"order {status.upper()} {action} {quantity} {symbol} -> {order_id}{fill}")
    return status, price


def net_quantity(client, symbol: str) -> int | None:
    """Net position in an NFO symbol (negative = short), 0 when absent, None when unknown."""
    try:
        r = client.positionbook()
    except Exception as exc:  # noqa: BLE001
        log(f"positionbook raised {exc!r}")
        return None
    if not ok(r):
        log(f"positionbook failed: {r}")
        return None
    for row in r.get("data") or []:
        if row.get("symbol") == symbol and row.get("exchange") == FO_EXCHANGE:
            try:
                return int(float(row.get("quantity") or 0))
            except (TypeError, ValueError):
                return None
    return 0


def short_after(client, symbol: str, status: str, want: int) -> int | None:
    """Short quantity actually held after a SELL: want if it completed, else the broker's word."""
    if status == "complete":
        return want
    q = net_quantity(client, symbol)
    if q is None:
        return None
    return max(0, -q)


def place_backstop(client, symbol: str, quantity: int, trigger: float) -> str | None:
    """Resting SL BUY that closes a short leg if the script is not there to do it."""
    trigger = round_tick(trigger)
    limit = round_tick(trigger * (1.0 + BACKSTOP_LIMIT_SLIP))
    if DRY_RUN:
        log(f"DRY_RUN backstop: BUY {quantity} {symbol} SL trigger {trigger:.2f} limit {limit:.2f}")
        return "DRY"
    try:
        r = client.placeorder(strategy=STRATEGY_TAG, symbol=symbol, action="BUY",
                              exchange=FO_EXCHANGE, price_type="SL", product=PRODUCT,
                              quantity=quantity, price=limit, trigger_price=trigger)
    except Exception as exc:  # noqa: BLE001
        log(f"backstop raised {exc!r} for {symbol}")
        return None
    if not ok(r):
        log(f"backstop REJECTED for {symbol}: {r}")
        return None
    log(f"backstop resting: BUY {quantity} {symbol} trigger {trigger:.2f} limit {limit:.2f} -> {r.get('orderid')}")
    return str(r.get("orderid") or "") or None


def stop_order_state(client, order_id: str) -> tuple[str, float | None]:
    """('open' | 'filled' | 'gone' | 'unknown', fill price)."""
    if not order_id or order_id == "DRY":
        return "gone", None
    try:
        r = client.orderstatus(order_id=order_id, strategy=STRATEGY_TAG)
    except Exception as exc:  # noqa: BLE001
        log(f"orderstatus raised {exc!r} for {order_id}")
        return "unknown", None
    if not ok(r):
        return "unknown", None
    data = r.get("data") or r
    raw = str(data.get("order_status") or data.get("status") or "").lower()
    try:
        price = float(data.get("average_price") or 0) or None
    except (TypeError, ValueError):
        price = None
    if "complete" in raw or "filled" in raw or "executed" in raw:
        return "filled", price
    if "cancel" in raw or "reject" in raw:
        return "gone", None
    return ("open" if raw else "unknown"), None


def _cancel(client, order_id: str) -> bool:
    if not order_id or order_id == "DRY":
        return True
    try:
        return ok(client.cancelorder(order_id=order_id, strategy=STRATEGY_TAG))
    except Exception as exc:  # noqa: BLE001
        log(f"cancelorder raised {exc!r} for {order_id}")
        return False


def release_backstop(client, p: dict, leg: str) -> tuple[str, float | None]:
    """Cancel a leg's backstop before buying the leg back: ('clear' | 'filled' | 'blocked', fill)."""
    order_id = p.get(f"{leg}_stop_id")
    if not order_id:
        return "clear", None
    status, price = stop_order_state(client, order_id)
    if status in ("filled", "gone"):
        p[f"{leg}_stop_id"] = None
        return ("filled", price) if status == "filled" else ("clear", None)
    if status == "open" and _cancel(client, order_id):
        seen = "unknown"
        for attempt in range(CANCEL_CONFIRM_TRIES):
            if attempt:
                time.sleep(CANCEL_CONFIRM_SECONDS)
            s, price = stop_order_state(client, order_id)
            if s in ("gone", "filled"):
                p[f"{leg}_stop_id"] = None
                return ("filled", price) if s == "filled" else ("clear", None)
            if s == "open":
                seen = "open"
        if seen == "unknown":
            p[f"{leg}_stop_id"] = None
            return "clear", None
    log(f"cannot confirm backstop {order_id} on {p[leg]} is gone; holding off the buy to avoid a double buy")
    return "blocked", None


# =============================================================================
# STATE
# =============================================================================

def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError) as exc:
            log(f"state unreadable ({exc!r}); starting fresh")
    return {"day": None, "done": False, "position": None, "closed": []}


def save_state(state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        os.replace(tmp, STATE_FILE)
    except OSError as exc:
        log(f"state save failed: {exc!r}")


# =============================================================================
# TRADE
# =============================================================================

def buy_back_leg(client, p: dict, leg: str, quote_now: dict) -> bool:
    """Close one short leg. True once it is flat (out price recorded), False to retry later."""
    qty = p.get(f"{leg}_qty") or 0
    if qty <= 0:
        return True
    fallback = quote_now.get("ask") or quote_now.get("ltp")
    if p["live"]:
        outcome, stop_fill = release_backstop(client, p, leg)
        if outcome == "blocked":
            return False
        if outcome == "filled":
            log(f"{p[leg]} was already bought back by its backstop at {stop_fill or '?'}")
            p[f"{leg}_out"], p[f"{leg}_qty"], p[f"{leg}_how"] = stop_fill or fallback, 0, "backstop"
            return True
        held = net_quantity(client, p[leg])          # buy only what is really short: never open a long
        if held is None:
            log(f"cannot read the position in {p[leg]}; retrying the buy-back after {EXIT_RETRY_SECONDS}s")
            return False
        if held >= 0:
            log(f"broker shows no short {p[leg]} (net {held}); nothing to buy back")
            p[f"{leg}_out"], p[f"{leg}_qty"], p[f"{leg}_how"] = fallback, 0, "not short at the broker"
            return True
        qty = min(qty, -held)
        status, fill = market_order(client, p[leg], "BUY", qty)
        if status != "complete":
            q = net_quantity(client, p[leg])
            if q == 0:
                log(f"broker shows no open {p[leg]}; it was closed elsewhere")
                p[f"{leg}_out"], p[f"{leg}_qty"], p[f"{leg}_how"] = fallback, 0, "closed elsewhere"
                return True
            log(f"buy-back of {p[leg]} {status} (broker net {q}); retrying after {EXIT_RETRY_SECONDS}s")
            return False
        p[f"{leg}_out"], p[f"{leg}_qty"], p[f"{leg}_how"] = fill or fallback, 0, "market" if fill else "market, ask"
        return True
    market_order(client, p[leg], "BUY", qty)
    if not fallback:
        return False
    p[f"{leg}_out"], p[f"{leg}_qty"], p[f"{leg}_how"] = fallback, 0, "paper ask"
    return True


def vix_at_range_time(client, today: date) -> float | None:
    """VIX at RANGE_AT: the live quote just after it, else the close of today's 09:15 candle."""
    if datetime.now(IST) <= at(today, RANGE_AT) + timedelta(minutes=BAR_MINUTES):
        v = quote(client, "INDIAVIX", INDEX_EXCHANGE).get("ltp")
        return float(v) if v else None
    try:
        res = client.history(symbol="INDIAVIX", exchange=INDEX_EXCHANGE, interval="5m",
                             start_date=str(today), end_date=str(today))
    except Exception as exc:  # noqa: BLE001
        log(f"VIX history raised {exc!r}")
        return None
    if not isinstance(res, pd.DataFrame) or res.empty:
        return None
    res.index = pd.to_datetime(res.index)
    res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
    first = res[res.index == at(today, RANGE_AT) - timedelta(minutes=BAR_MINUTES)]
    return float(first["close"].iloc[0]) if len(first) else None


def day_range(client, state, today: date) -> dict | None:
    """Today's E, range and day-filter verdict from the RANGE_AT VIX. Worked out once, then kept in state."""
    r = state.get("range")
    if r and r.get("day") == str(today) and "prev_range" in r:
        return r
    vix, ctx = vix_at_range_time(client, today), day_context(client, today)
    if not vix or not ctx:
        log(f"expected range not available yet: VIX {vix}, day context {ctx}")
        return None
    e = expected_move(ctx["open"], vix)
    r = {"day": str(today), "vix": vix, "open": ctx["open"], "E": e, "lo": ctx["open"] - RANGE_E * e,
         "hi": ctx["open"] + RANGE_E * e, "skip": skip_reason(ctx["prev_range"], ctx["first_bar"], e),
         "prev_range": ctx["prev_range"], "first_bar": ctx["first_bar"]}
    state["range"] = r
    save_state(state)
    log(f"EXPECTED RANGE: VIX {vix:.2f}, open {r['open']:.2f}, E {e:.0f} pts, range {r['lo']:.0f} - {r['hi']:.0f} "
        f"({RANGE_E:g} E); yesterday ({ctx['prev_day']}) range {ctx['prev_range']:.0f} pts = "
        f"{ctx['prev_range'] / e:.2f} E, 09:15 candle {ctx['first_bar']:.0f} pts = {ctx['first_bar'] / e:.2f} E")
    return r


def enter(client, state, today: date) -> None:
    state["done"] = True
    save_state(state)
    r = day_range(client, state, today)
    if not r:
        log("no trade today: range unknown")
        return
    if r["skip"]:
        log(f"DAY FILTER: no straddle today, {r['skip']}")
        state["skipped"] = state.get("skipped", []) + [{"day": str(today), "vix": r["vix"], "E": r["E"], "why": r["skip"]}]
        save_state(state)
        return
    ext = None
    for attempt in range(3):
        ext = today_extremes(client, today, ENTRY_AT)
        if ext:
            break
        if attempt < 2:
            time.sleep(5)
    if ext is None:
        log("no trade today: today's candles unavailable, cannot check the range was held until the entry")
        return
    if ext[0] >= r["hi"] or ext[1] <= r["lo"]:
        log(f"no trade today: NIFTY already left {r['lo']:.0f} - {r['hi']:.0f} before {ENTRY_AT:%H:%M} "
            f"(high {ext[0]:.2f}, low {ext[1]:.2f})")
        return
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    if not spot:
        log("no trade today: no NIFTY quote")
        return
    vix, day_open, e, lo, hi, spot = r["vix"], r["open"], r["E"], r["lo"], r["hi"], float(spot)
    expiry = nearest_expiry(client, today)
    legs = atm_legs(client, expiry) if expiry else None
    if not legs:
        log("no trade today: option legs could not be resolved")
        return
    ce, pe = book(client, legs["CE"]["symbol"]), book(client, legs["PE"]["symbol"])
    if not (ce.get("bid") and pe.get("bid") and ce.get("ltp") and pe.get("ltp")):
        log(f"no trade today: empty book (CE {ce}, PE {pe})")
        return
    qty = LOTS * legs["CE"]["lotsize"]
    if qty <= 0:
        log(f"no trade today: lot size unknown ({legs})")
        return

    apply_live_guard()
    if not DRY_RUN and not assert_live_allowed(client):
        log("no trade today: live trading not allowed")
        return
    enough, margin_text = margin_check(client, legs, qty)
    if DRY_RUN:
        log(f"DRY_RUN margin check: {margin_text} -> {'would trade' if enough else 'LIVE WOULD SKIP TODAY'}")
    elif not enough:
        log(f"no trade today: not enough margin, {margin_text}")
        return
    else:
        log(f"margin check: {margin_text}")

    expiry_day = datetime.strptime(expiry, "%d%b%y").date() == today
    p = {
        "live": not DRY_RUN,
        "opened": datetime.now(IST).isoformat(timespec="seconds"), "vix": vix, "open": day_open, "E": e,
        "lo": lo, "hi": hi, "spot_in": spot, "prev_range": r["prev_range"], "first_bar": r["first_bar"],
        "expiry": expiry, "expiry_day": expiry_day, "qty": qty,
        "ce": legs["CE"]["symbol"], "pe": legs["PE"]["symbol"],
        "ce_in": ce["bid"], "pe_in": pe["bid"], "ltp_in": ce["ltp"] + pe["ltp"],
        "spread_in": (ce["ask"] or ce["bid"]) - ce["bid"] + (pe["ask"] or pe["bid"]) - pe["bid"],
        "ce_qty": 0, "pe_qty": 0, "ce_stop_id": None, "pe_stop_id": None,
    }
    quotes_in = {"ce": ce, "pe": pe}

    # sell the legs one by one; a leg that cannot be sold unwinds the one already sold
    for leg in LEGS:
        status, fill = market_order(client, p[leg], "SELL", qty)
        held = qty if DRY_RUN else short_after(client, p[leg], status, qty)
        if held is None:
            log(f"CANNOT READ the position in {p[leg]} after the sell ({status}); CHECK THE BROKER BY HAND")
            held = qty   # assume the worst: treat it as short so the exit path buys it back
        if held:
            p[f"{leg}_qty"] = held
            if fill:
                p[f"{leg}_in"] = fill
            state["position"] = p
            save_state(state)
            continue
        log(f"SELL {p[leg]} did not fill ({status}); no straddle today")
        for other in LEGS:
            if other != leg and p[f"{other}_qty"]:
                log(f"buying back {p[other]} so no single short leg is left open")
                while not buy_back_leg(client, p, other, book(client, p[other])) and not _shutdown:
                    time.sleep(EXIT_RETRY_SECONDS)
        state["position"] = None
        save_state(state)
        return

    for leg in LEGS:
        p[f"{leg}_stop_id"] = place_backstop(client, p[leg], p[f"{leg}_qty"], p[f"{leg}_in"] * BACKSTOP_MULT)
        if p[f"{leg}_stop_id"] is None:
            log(f"WARNING: no backstop on {p[leg]}; the position is protected only while this script runs")
    state["position"] = p
    save_state(state)
    log_quotes(datetime.now(IST), spot, quotes_in["ce"], quotes_in["pe"], "entry")
    how = "at the fill" if p["live"] else "at the bid"
    log(f"{mode()} SELL straddle {expiry}{' (expiry day)' if expiry_day else ''}: {p['ce']} {how} "
        f"{p['ce_in']:.2f} (bid {ce['bid']}, ask {ce.get('ask')}, ltp {ce['ltp']:.2f}) + {p['pe']} {how} "
        f"{p['pe_in']:.2f} (bid {pe['bid']}, ask {pe.get('ask')}, ltp {pe['ltp']:.2f}) x{qty}; NIFTY {spot:.2f}; "
        f"combined ltp {p['ltp_in']:.2f}, premium stop at {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}; "
        f"exit {SQUARE_OFF:%H:%M}")


def leave(client, state, why: str) -> bool:
    """Buy back every open leg. True once the straddle is flat and booked, False to retry."""
    p = state["position"]
    last = p.get("exit_try_at")
    if last is not None and time.time() - last < EXIT_RETRY_SECONDS:
        return False
    p["exit_try_at"] = time.time()
    quotes_out = {leg: book(client, p[leg]) for leg in LEGS}
    if not p["live"] and not all((quotes_out[leg].get("ask") or quotes_out[leg].get("ltp")) for leg in LEGS):
        log(f"exit ({why}): no option price yet, retrying")
        p["exit_try_at"] = None
        return False
    flat = True
    for leg in LEGS:
        if not buy_back_leg(client, p, leg, quotes_out[leg]):
            flat = False
        save_state(state)
    if not flat:
        log(f"exit ({why}): a leg is still open; retrying")
        return False
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    rs = sum((p[f"{leg}_in"] - p[f"{leg}_out"]) for leg in LEGS) * p["qty"]
    ltp_now = sum((quotes_out[leg].get("ltp") or p[f"{leg}_out"]) for leg in LEGS)
    rs_ltp = (p["ltp_in"] - ltp_now) * p["qty"]
    log_quotes(datetime.now(IST), spot, quotes_out["ce"], quotes_out["pe"], f"exit: {why}")
    p.pop("exit_try_at", None)
    state["closed"].append({**p, "closed": datetime.now(IST).isoformat(timespec="seconds"), "why": why,
                            "spot_out": spot, "rs": rs, "rs_ltp": rs_ltp})
    state["position"] = None
    save_state(state)
    log(f"{'LIVE' if p['live'] else 'DRY'} BUY BACK straddle ({why}): {p['ce']} at {p['ce_out']:.2f} "
        f"({p.get('ce_how')}), {p['pe']} at {p['pe_out']:.2f} ({p.get('pe_how')}); NIFTY {spot}; "
        f"Rs {rs:+,.0f} at {'fills' if p['live'] else 'bid/ask'}, Rs {rs_ltp:+,.0f} at LTP (before charges)")
    return True


def closed_outside(client, state) -> str | None:
    """A live leg flat at the broker (backstop fill or a hand exit): mark it and say why, else None."""
    p = state["position"]
    if not p or not p["live"]:
        return None
    gone = []
    for leg in LEGS:
        if (p.get(f"{leg}_qty") or 0) > 0 and net_quantity(client, p[leg]) == 0:
            gone.append(leg)
    if not gone:
        return None
    time.sleep(OUTSIDE_RECHECK_SECONDS)
    reasons = []
    for leg in gone:
        if net_quantity(client, p[leg]) != 0:
            continue
        st, price = stop_order_state(client, p.get(f"{leg}_stop_id"))
        if st == "filled":
            how = "backstop"
        else:
            how = "closed outside the strategy"
            if p.get(f"{leg}_stop_id") and not _cancel(client, p[f"{leg}_stop_id"]):
                log(f"COULD NOT CANCEL backstop {p[f'{leg}_stop_id']} on {p[leg]} - CANCEL IT BY HAND AT THE BROKER")
        q = book(client, p[leg])
        p[f"{leg}_out"] = price or q.get("ask") or q.get("ltp") or p[f"{leg}_in"]
        p[f"{leg}_qty"], p[f"{leg}_how"], p[f"{leg}_stop_id"] = 0, how, None
        reasons.append(f"{p[leg]} {how}")
        log(f"{p[leg]} is flat at the broker ({how}), out at {p[f'{leg}_out']:.2f}")
    save_state(state)
    return "; ".join(reasons) or None


def summary(state) -> None:
    tot = state.get("closed", [])
    if not tot:
        log("no trades yet")
        return
    net = [t["rs"] for t in tot]
    w, lo = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    live = sum(1 for t in tot if t.get("live"))
    log(f"trades so far {len(tot)} ({live} live): win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
        f"PF {w / lo if lo else float('inf'):.2f}, Rs {sum(net):+,.0f} at bid/ask or fills, "
        f"Rs {sum(t['rs_ltp'] for t in tot):+,.0f} at LTP (before charges, about Rs 150-250 a day)")


# =============================================================================
# SHADOW (logging only)
# =============================================================================

def today_extremes(client, today: date, until: dtime) -> tuple[float, float] | None:
    """(high, low) of today's NIFTY 5m candles that closed by `until`, or None."""
    try:
        res = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE, interval="5m",
                             start_date=str(today), end_date=str(today))
    except Exception as exc:  # noqa: BLE001
        log(f"NIFTY history raised {exc!r}")
        return None
    if not isinstance(res, pd.DataFrame) or res.empty:
        return None
    res = res[~res.index.duplicated(keep="last")].sort_index()
    res.index = pd.to_datetime(res.index)
    res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
    start = at(today, dtime(9, 15))
    sel = res[(res.index >= start) & (res.index + timedelta(minutes=BAR_MINUTES) <= at(today, until))]
    if sel.empty:
        return None
    return float(sel["high"].max()), float(sel["low"].min())


def shadow_enter(client, state, today: date, sh: dict) -> None:
    sh["done"] = True
    save_state(state)
    if datetime.now(IST).time() > SHADOW_LATEST_ENTRY:
        log(f"{SHADOW_TAG} started after {SHADOW_LATEST_ENTRY:%H:%M}; no shadow straddle today")
        return
    r = day_range(client, state, today)
    if not r:
        log(f"{SHADOW_TAG} no shadow straddle today: range unknown")
        return
    if r.get("skip"):
        log(f"{SHADOW_TAG} no shadow straddle today: day filter, {r['skip']}")
        return
    ext = today_extremes(client, today, SHADOW_ENTRY_AT)
    if ext is None:
        log(f"{SHADOW_TAG} no shadow straddle today: today's candles unavailable")
        return
    high, low = ext
    if high >= r["hi"] or low <= r["lo"]:
        log(f"{SHADOW_TAG} no shadow straddle today: NIFTY already left {r['lo']:.0f} - {r['hi']:.0f} "
            f"before {SHADOW_ENTRY_AT:%H:%M} (high {high:.2f}, low {low:.2f})")
        return
    expiry = nearest_expiry(client, today)
    legs = atm_legs(client, expiry) if expiry else None
    if not legs:
        log(f"{SHADOW_TAG} no shadow straddle today: option legs could not be resolved")
        return
    ce, pe = book(client, legs["CE"]["symbol"]), book(client, legs["PE"]["symbol"])
    if not (ce.get("bid") and pe.get("bid") and ce.get("ltp") and pe.get("ltp")):
        log(f"{SHADOW_TAG} no shadow straddle today: empty book (CE {ce}, PE {pe})")
        return
    qty = LOTS * legs["CE"]["lotsize"]
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    sh["position"] = {
        "opened": datetime.now(IST).isoformat(timespec="seconds"), "expiry": expiry, "qty": qty,
        "lo": r["lo"], "hi": r["hi"], "ce": legs["CE"]["symbol"], "pe": legs["PE"]["symbol"],
        "ce_in": ce["bid"], "pe_in": pe["bid"], "ltp_in": ce["ltp"] + pe["ltp"], "spot_in": spot,
    }
    save_state(state)
    log_quotes(datetime.now(IST), spot, ce, pe, "entry", SHADOW_QUOTES_FILE)
    log(f"{SHADOW_TAG} sold straddle {expiry}: {legs['CE']['symbol']} at the bid {ce['bid']} + "
        f"{legs['PE']['symbol']} at the bid {pe['bid']} x{qty}; NIFTY {spot}; combined ltp "
        f"{ce['ltp'] + pe['ltp']:.2f}, premium stop at {(1 + PREMIUM_STOP) * (ce['ltp'] + pe['ltp']):.2f}; "
        f"range {r['lo']:.0f} - {r['hi']:.0f}; exit {SQUARE_OFF:%H:%M}; logging only, no order")


def shadow_exit(client, state, sh: dict, why: str) -> bool:
    """Book the shadow at the ask. True once booked, False to retry (no price yet)."""
    p = sh["position"]
    ce, pe = book(client, p["ce"]), book(client, p["pe"])
    ce_out, pe_out = ce.get("ask") or ce.get("ltp"), pe.get("ask") or pe.get("ltp")
    if not (ce_out and pe_out):
        return False
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    rs = (p["ce_in"] - ce_out + p["pe_in"] - pe_out) * p["qty"]
    rs_ltp = (p["ltp_in"] - (ce.get("ltp") or ce_out) - (pe.get("ltp") or pe_out)) * p["qty"]
    log_quotes(datetime.now(IST), spot, ce, pe, f"exit: {why}", SHADOW_QUOTES_FILE)
    sh.setdefault("closed", []).append({**p, "closed": datetime.now(IST).isoformat(timespec="seconds"),
                                        "why": why, "ce_out": ce_out, "pe_out": pe_out, "spot_out": spot,
                                        "rs": rs, "rs_ltp": rs_ltp})
    sh["position"], sh["exit_why"] = None, None
    save_state(state)
    log(f"{SHADOW_TAG} bought back straddle ({why}): {p['ce']} at the ask {ce_out}, {p['pe']} at the ask "
        f"{pe_out}; NIFTY {spot}; Rs {rs:+,.0f} at bid/ask, Rs {rs_ltp:+,.0f} at LTP (before charges)")
    return True


def shadow_tick(client, state, today: date, spot: float | None = None) -> None:
    """Open, watch and close the shadow. Cheap before its entry time: no calls."""
    sh = state.setdefault(SHADOW_KEY, {"closed": []})
    if sh.get("day") != str(today):
        sh.update(day=str(today), done=False, position=None, last_bar=None, exit_why=None)
        sh.setdefault("closed", [])
    now = datetime.now(IST)
    p = sh.get("position")
    if p is None:
        if not sh["done"] and now >= at(today, SHADOW_ENTRY_AT) + timedelta(seconds=BAR_DELAY):
            shadow_enter(client, state, today, sh)
        return
    why = sh.get("exit_why")
    if not why:
        if now >= at(today, SQUARE_OFF):
            why = "15:15 exit"
        else:
            spot = spot or quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
            if spot and range_broken(float(spot), p["lo"], p["hi"]):
                why = f"range stop: NIFTY {float(spot):.2f} outside {p['lo']:.0f} - {p['hi']:.0f}"
            else:
                m = (now.hour * 60 + now.minute) // BAR_MINUTES * BAR_MINUTES
                bar_close = datetime.combine(today, dtime(m // 60, m % 60), tzinfo=IST) + timedelta(seconds=BAR_DELAY)
                if now >= bar_close and sh.get("last_bar") != bar_close.isoformat():
                    sh["last_bar"] = bar_close.isoformat()
                    ce, pe = book(client, p["ce"]), book(client, p["pe"])
                    log_quotes(now, spot, ce, pe, "5m", SHADOW_QUOTES_FILE)
                    if ce.get("ltp") and pe.get("ltp"):
                        comb = ce["ltp"] + pe["ltp"]
                        log(f"{SHADOW_TAG} open: NIFTY {spot}, combined ltp {comb:.2f} (entry {p['ltp_in']:.2f}), "
                            f"buy-back at ask {(ce.get('ask') or 0) + (pe.get('ask') or 0):.2f}")
                        if premium_stop_hit(comb, p["ltp_in"]):
                            why = f"premium stop: combined ltp {comb:.2f} >= {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"
        if why:
            sh["exit_why"] = why
            save_state(state)
    if why:
        shadow_exit(client, state, sh, why)


def wait_for_entry(client, state, today: date) -> bool:
    """Wait for ENTRY_AT, fixing the range at RANGE_AT and running the shadow meanwhile. False on shutdown."""
    next_range = at(today, RANGE_AT) + timedelta(seconds=BAR_DELAY)
    while not _shutdown:
        now = datetime.now(IST)
        if now >= at(today, ENTRY_AT) + timedelta(seconds=BAR_DELAY):
            return True
        if now >= next_range and not day_range(client, state, today):
            next_range = now + timedelta(seconds=30)
        elif now >= next_range:
            next_range = at(today, SQUARE_OFF)      # fixed for the day
        shadow_tick(client, state, today)
        time.sleep(POLL_SECONDS)
    return False


def shadow_run(client, state, today: date) -> None:
    """After the main book is done: keep running the shadow until it is done or the day ends."""
    while not _shutdown and datetime.now(IST) < at(today, END_OF_DAY):
        shadow_tick(client, state, today)
        sh = state[SHADOW_KEY]
        if sh["done"] and not sh.get("position"):
            return
        time.sleep(POLL_SECONDS)


def shadow_summary(state) -> None:
    shadow = state.get(SHADOW_KEY, {}).get("closed", [])
    if not shadow:
        log(f"{SHADOW_TAG} no shadow trades yet")
        return
    net = [t["rs"] for t in shadow]
    w, lo = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    main_by_day = {}
    for t in state.get("closed", []):
        main_by_day[str(t.get("opened", ""))[:10]] = main_by_day.get(str(t.get("opened", ""))[:10], 0) + t["rs"]
    both = [(t["rs"], main_by_day[str(t["opened"])[:10]]) for t in shadow if str(t["opened"])[:10] in main_by_day]
    log(f"{SHADOW_TAG} shadow trades so far {len(shadow)}: win {sum(x > 0 for x in net) / len(shadow) * 100:.0f}%, "
        f"PF {w / lo if lo else float('inf'):.2f}, Rs {sum(net):+,.0f} at bid/ask; on the {len(both)} days both "
        f"traded: shadow Rs {sum(a for a, _ in both):+,.0f} vs {ENTRY_AT:%H:%M} Rs {sum(b for _, b in both):+,.0f}")


# =============================================================================
# STRANGLE (logging only, own thread, own state file)
# =============================================================================

def strangle_strikes(centre: float, e: float) -> tuple[int, int]:
    """(CE, PE) round strikes nearest centre + E and centre - E."""
    return (int(round((centre + e) / STRANGLE_STEP)) * STRANGLE_STEP,
            int(round((centre - e) / STRANGLE_STEP)) * STRANGLE_STEP)


def strangle_vix(client, today: date) -> float | None:
    """Mean of the 09:45, 09:50 and 09:55 VIX 5m closes, or None until all three are there."""
    res = client.history(symbol="INDIAVIX", exchange=INDEX_EXCHANGE, interval="5m",
                         start_date=str(today), end_date=str(today))
    if not isinstance(res, pd.DataFrame) or res.empty:
        return None
    res.index = pd.to_datetime(res.index)
    res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
    res = res[~res.index.duplicated(keep="last")]
    sel = res[res.index.isin([at(today, t) for t in STRANGLE_VIX_BARS])]
    return float(sel["close"].mean()) if len(sel) == len(STRANGLE_VIX_BARS) else None


def strangle_save(st: dict) -> None:
    tmp = STRANGLE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str))
    os.replace(tmp, STRANGLE_FILE)


def strangle_load(today: date) -> dict:
    st = {"closed": []}
    if STRANGLE_FILE.exists():
        st = json.loads(STRANGLE_FILE.read_text())
    if st.get("day") != str(today):
        st.update(day=str(today), done=False, open={})
    return st


def strangle_enter(client, st: dict, r: dict | None, today: date) -> str | None:
    """Open both versions. None once settled for the day, else what is still missing."""
    if not r or r.get("day") != str(today):
        return "day range unknown"
    if r.get("skip"):
        log(f"[strangle] none today: day filter, {r['skip']}")
        return None
    ext = today_extremes(client, today, ENTRY_AT)
    if ext is None:
        return "today's candles unavailable"
    if ext[0] >= r["hi"] or ext[1] <= r["lo"]:
        log(f"[strangle] none today: NIFTY already left {r['lo']:.0f} - {r['hi']:.0f} before {ENTRY_AT:%H:%M}")
        return None
    vix = strangle_vix(client, today)
    if not vix:
        return "09:45-10:00 VIX candles unavailable"
    expiry = nearest_expiry(client, today)
    legs = atm_legs(client, expiry) if expiry else None
    if not legs or legs["CE"]["lotsize"] <= 0:
        return "expiry or lot size unavailable"
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    if not spot:
        return "no NIFTY quote"
    spot, qty, opened = float(spot), LOTS * legs["CE"]["lotsize"], {}
    for name, centre in (("open", r["open"]), ("spot", spot)):
        e = expected_move(centre, vix)
        lo, hi = centre - RANGE_E * e, centre + RANGE_E * e
        if range_broken(spot, lo, hi):
            log(f"[strangle {name}] none today: NIFTY {spot:.2f} is outside {lo:.0f} - {hi:.0f}")
            continue
        kc, kp = strangle_strikes(centre, e)
        ce_sym, pe_sym = f"{UNDERLYING}{expiry}{kc}CE", f"{UNDERLYING}{expiry}{kp}PE"
        ce, pe = book(client, ce_sym), book(client, pe_sym)
        if not (ce.get("bid") and pe.get("bid") and ce.get("ltp") and pe.get("ltp")):
            return f"empty book ({ce_sym} {ce}, {pe_sym} {pe})"
        opened[name] = {
            "opened": datetime.now(IST).isoformat(timespec="seconds"), "expiry": expiry, "qty": qty,
            "vix_avg": vix, "E": e, "lo": lo, "hi": hi, "spot_in": spot, "ce": ce_sym, "pe": pe_sym,
            "ce_in": ce["bid"], "pe_in": pe["bid"], "ltp_in": ce["ltp"] + pe["ltp"]}
    for name, p in opened.items():
        log(f"[strangle {name}] sold {p['ce']} at the bid {p['ce_in']} + {p['pe']} at the bid {p['pe_in']} "
            f"x{qty}; 09:45-10:00 VIX {vix:.2f}, E {p['E']:.0f}, range {p['lo']:.0f} - {p['hi']:.0f}; NIFTY "
            f"{spot:.2f}; premium stop at {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}; logging only, no order")
    st["open"] = opened
    return None


def strangle_watch(client, st: dict, today: date) -> None:
    """One look at the open versions: range and 15:15 every time, the premium once per 5m candle."""
    now = datetime.now(IST)
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    m = (now.hour * 60 + now.minute) // BAR_MINUTES * BAR_MINUTES
    bar = datetime.combine(today, dtime(m // 60, m % 60), tzinfo=IST) + timedelta(seconds=BAR_DELAY)
    for name, p in list(st["open"].items()):
        why = p.get("exit_why")
        if not why and now >= at(today, SQUARE_OFF):
            why = "15:15 exit"
        if not why and spot and range_broken(float(spot), p["lo"], p["hi"]):
            why = f"range stop: NIFTY {float(spot):.2f} outside {p['lo']:.0f} - {p['hi']:.0f}"
        new_bar = now >= bar and p.get("last_bar") != bar.isoformat()
        if not why and not new_bar:
            continue
        ce, pe = book(client, p["ce"]), book(client, p["pe"])
        if not why:
            p["last_bar"] = bar.isoformat()
            if not (ce.get("ltp") and pe.get("ltp")):
                continue
            comb = ce["ltp"] + pe["ltp"]
            log(f"[strangle {name}] open: NIFTY {spot}, combined ltp {comb:.2f} (entry {p['ltp_in']:.2f})")
            if not premium_stop_hit(comb, p["ltp_in"]):
                continue
            why = f"premium stop: combined ltp {comb:.2f} >= {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"
        p["exit_why"] = why
        ce_out, pe_out = ce.get("ask") or ce.get("ltp"), pe.get("ask") or pe.get("ltp")
        if not (ce_out and pe_out):
            continue                        # no price yet: retried on the next look
        rs = (p["ce_in"] - ce_out + p["pe_in"] - pe_out) * p["qty"]
        st["closed"].append({**p, "version": name, "closed": now.isoformat(timespec="seconds"), "why": why,
                             "ce_out": ce_out, "pe_out": pe_out, "spot_out": spot, "rs": rs})
        del st["open"][name]
        strangle_save(st)
        log(f"[strangle {name}] bought back ({why}): {p['ce']} at the ask {ce_out}, {p['pe']} at the ask "
            f"{pe_out}; NIFTY {spot}; Rs {rs:+,.0f} at bid/ask (before charges)")


def strangle_thread(state: dict, today: date) -> None:
    """The strangle's whole day. Only reads the straddle's `state`; any error is logged and retried."""
    client = st = None
    errors = 0
    while not _shutdown and datetime.now(IST) < at(today, END_OF_DAY):
        wait = STRANGLE_POLL_SECONDS
        try:
            client = client or build_client()
            st = st or strangle_load(today)
            now = datetime.now(IST)
            if st["open"]:
                strangle_watch(client, st, today)
            elif st["done"]:
                return
            elif now.time() > LATEST_ENTRY:
                log(f"[strangle] none today: {st.get('missing') or f'started after {LATEST_ENTRY:%H:%M}'}")
                st["done"] = True
                strangle_save(st)
            elif now >= at(today, ENTRY_AT) + timedelta(seconds=BAR_DELAY):
                st["missing"] = strangle_enter(client, st, state.get("range"), today)
                if st["missing"]:
                    wait = STRANGLE_RETRY_SECONDS
                else:
                    st["done"] = True
                    strangle_save(st)
        except Exception as exc:  # noqa: BLE001 - logging only, it must never disturb the straddle
            errors += 1
            wait = STRANGLE_RETRY_SECONDS
            if errors <= 5:
                log(f"[strangle] error, retrying: {exc!r}")
        time.sleep(wait)


# =============================================================================
# CUT THE LOSER AT 0.5 E (logging only, own thread, own state file)
# =============================================================================

def cut_losing_leg(spot: float, strike: float, e: float) -> str | None:
    """"ce" or "pe" when NIFTY is CUT_MOVE_E x E or more from the strike, else None."""
    if abs(spot - strike) < CUT_MOVE_E * e:
        return None
    return "ce" if spot > strike else "pe"


def cut_save(st: dict) -> None:
    tmp = CUT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str))
    os.replace(tmp, CUT_FILE)


def cut_load(today: date) -> dict:
    st = {"closed": []}
    if CUT_FILE.exists():
        st = json.loads(CUT_FILE.read_text())
    if st.get("day") != str(today):
        st.update(day=str(today), done=False, open=None)
    return st


def cut_adopt(state: dict, now: datetime) -> dict | None:
    """A paper copy of the straddle opened today once both its legs are filled, else None."""
    p = dict(state.get("position") or {})
    if not (p.get("opened") and p.get("ce_qty") and p.get("pe_qty")):
        return None
    opened = datetime.fromisoformat(p["opened"])
    if opened.date() != now.date() or now < opened + timedelta(seconds=CUT_ADOPT_SECONDS):
        return None
    keys = ("opened", "expiry", "qty", "E", "lo", "hi", "spot_in", "ce", "pe", "ce_in", "pe_in", "ltp_in")
    c = {k: p[k] for k in keys}
    c["strike"] = float(p["ce"].removeprefix(f"{UNDERLYING}{p['expiry']}").removesuffix("CE"))
    # the entry candle itself is not checked, as in the backtest
    c["last_bar"] = cut_bar(opened).isoformat()
    log(f"[cut] copied the straddle {p['ce']} {p['ce_in']:.2f} + {p['pe']} {p['pe_in']:.2f} x{p['qty']}; buys back "
        f"the loser when a 5m candle closes at or beyond {c['strike'] - CUT_MOVE_E * p['E']:.0f} / "
        f"{c['strike'] + CUT_MOVE_E * p['E']:.0f}; logging only, no order")
    return c


def cut_bar(now: datetime) -> datetime:
    """Start of the 5m candle `now` is in, which is the close of the last completed one."""
    return now.replace(minute=now.minute // BAR_MINUTES * BAR_MINUTES, second=0, microsecond=0)


def cut_watch(client, st: dict, today: date) -> None:
    """One look at the paper copy: range and 15:15 every time, premium stop and the cut once per 5m candle."""
    now, p = datetime.now(IST), st["open"]
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    bar = cut_bar(now)
    why = p.get("exit_why")
    if not why and now >= at(today, SQUARE_OFF):
        why = "15:15 exit"
    if not why and spot and range_broken(float(spot), p["lo"], p["hi"]):
        why = f"range stop: NIFTY {float(spot):.2f} outside {p['lo']:.0f} - {p['hi']:.0f}"
    new_bar = now >= bar + timedelta(seconds=BAR_DELAY) and p["last_bar"] != bar.isoformat()
    if not why and not new_bar:
        return
    held = [leg for leg in LEGS if leg != p.get("cut_leg")]
    books = {leg: book(client, p[leg]) for leg in held}
    if not why:
        if not spot or not all(books[leg].get("ltp") for leg in held):
            return                          # same candle retried on the next look
        comb = sum(books[leg]["ltp"] for leg in held) + (p.get("cut_ltp") or 0)
        if premium_stop_hit(comb, p["ltp_in"]):
            why = f"premium stop: combined ltp {comb:.2f} >= {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"
    if not why:
        lose = cut_losing_leg(float(spot), p["strike"], p["E"])
        if lose and len(held) == 2 and bar.time() <= CUT_LATEST:
            price = books[lose].get("ask") or books[lose]["ltp"]
            p.update(cut_leg=lose, cut_at=now.isoformat(timespec="seconds"), cut_spot=float(spot),
                     cut_ltp=books[lose]["ltp"])
            p[f"{lose}_out"] = price
            log(f"[cut] NIFTY {float(spot):.2f} is {abs(float(spot) - p['strike']):.0f} pts from {p['strike']:.0f}: "
                f"bought back {p[lose]} at the ask {price} (Rs {(p[f'{lose}_in'] - price) * p['qty']:+,.0f}), "
                f"keeping {p['pe' if lose == 'ce' else 'ce']}; logging only, no order")
        else:
            log(f"[cut] open: NIFTY {spot}, combined ltp {comb:.2f} (entry {p['ltp_in']:.2f})"
                f"{', ' + p['cut_leg'].upper() + ' cut' if p.get('cut_leg') else ''}")
        p["last_bar"] = bar.isoformat()
        cut_save(st)
        return
    p["exit_why"] = why
    out = {f"{leg}_out": books[leg].get("ask") or books[leg].get("ltp") for leg in held}
    if not all(out.values()):
        return                              # no price yet: retried on the next look
    done = {**p, **out, "closed": now.isoformat(timespec="seconds"), "why": why, "spot_out": spot}
    done["rs"] = sum(done[f"{leg}_in"] - done[f"{leg}_out"] for leg in LEGS) * done["qty"]
    st["closed"].append(done)
    st["open"], st["done"] = None, True
    cut_save(st)
    log(f"[cut] bought back ({why}): {' + '.join(f'{p[leg]} at the ask {out[f'{leg}_out']}' for leg in held)}; "
        f"NIFTY {spot}; {p['cut_leg'].upper() + ' was cut at ' + p['cut_at'][11:16] if p.get('cut_leg') else 'no cut today'}; "
        f"Rs {done['rs']:+,.0f} (before charges)")


def cut_thread(state: dict, today: date) -> None:
    """The cut rule's whole day. Only reads the straddle's `state`; any error is logged and retried."""
    client = st = None
    errors = 0
    while not _shutdown and datetime.now(IST) < at(today, END_OF_DAY):
        wait = STRANGLE_POLL_SECONDS
        try:
            client = client or build_client()
            st = st or cut_load(today)
            now = datetime.now(IST)
            if st["open"]:
                cut_watch(client, st, today)
            elif st["done"]:
                return
            else:
                st["open"] = cut_adopt(state, now)
                if st["open"]:
                    cut_save(st)
                elif now.time() > CUT_GIVE_UP and not state.get("position"):
                    log("[cut] none today: no open straddle to copy")
                    st["done"] = True
                    cut_save(st)
        except Exception as exc:  # noqa: BLE001 - logging only, it must never disturb the straddle
            errors += 1
            wait = STRANGLE_RETRY_SECONDS
            if errors <= 5:
                log(f"[cut] error, retrying: {exc!r}")
        time.sleep(wait)


# =============================================================================
# MAIN LOOP
# =============================================================================

def manage(client, state, today: date) -> None:
    """Watch the open straddle until a stop or 15:15."""
    p = state["position"]
    log(f"watching: range {p['lo']:.0f} - {p['hi']:.0f}, premium stop {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"
        f"{', LIVE' if p['live'] else ''}")
    last_bar = None
    next_outside = time.monotonic() + OUTSIDE_CHECK_SECONDS
    exit_why = None                 # once an exit starts it is retried until flat
    while not _shutdown and state["position"]:
        now = datetime.now(IST)
        if exit_why:
            if leave(client, state, exit_why):
                break
            time.sleep(POLL_SECONDS)
            continue
        if now >= at(today, SQUARE_OFF):
            exit_why = "15:15 exit"
            continue
        if p["live"] and time.monotonic() >= next_outside:
            next_outside = time.monotonic() + OUTSIDE_CHECK_SECONDS
            gone = closed_outside(client, state)
            if gone:
                exit_why = f"leg closed at the broker ({gone})"
                continue
        spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
        shadow_tick(client, state, today, float(spot) if spot else None)
        if spot and range_broken(float(spot), p["lo"], p["hi"]):
            exit_why = f"range stop: NIFTY {float(spot):.2f} outside {p['lo']:.0f} - {p['hi']:.0f}"
            continue
        m = (now.hour * 60 + now.minute) // BAR_MINUTES * BAR_MINUTES
        bar_close = datetime.combine(today, dtime(m // 60, m % 60), tzinfo=IST) + timedelta(seconds=BAR_DELAY)
        if now >= bar_close and last_bar != bar_close:
            last_bar = bar_close
            ce, pe = book(client, p["ce"]), book(client, p["pe"])
            log_quotes(now, spot, ce, pe, "5m")
            if ce.get("ltp") and pe.get("ltp"):
                comb = ce["ltp"] + pe["ltp"]
                log(f"open straddle: NIFTY {spot}, combined ltp {comb:.2f} (entry {p['ltp_in']:.2f}), "
                    f"buy-back at ask {(ce.get('ask') or 0) + (pe.get('ask') or 0):.2f}")
                if premium_stop_hit(comb, p["ltp_in"]):
                    exit_why = f"premium stop: combined ltp {comb:.2f} >= {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"
                    continue
        time.sleep(POLL_SECONDS)
    if state["position"] and state["position"].get("live"):
        log("WARNING: stopping with a LIVE straddle open; the backstops and the broker's MIS square-off remain")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    now = datetime.now(IST)
    today = now.date()
    log(f"{STRATEGY_TAG} starting, {'DRY_RUN - no order is sent' if DRY_RUN else 'LIVE - REAL ORDERS'}: "
        f"sell ATM CE + PE (nearest weekly) at {ENTRY_AT:%H:%M} (range from the {RANGE_AT:%H:%M} VIX); exit on NIFTY outside 09:15 open +/- "
        f"{RANGE_E:g} x E (E = open x VIX / 100 / sqrt(252)), combined premium +{PREMIUM_STOP:.0%}, or "
        f"{SQUARE_OFF:%H:%M}; {LOTS} lot {PRODUCT}; backstop {BACKSTOP_MULT:g}x per leg; skip the day if "
        f"yesterday's range > {SKIP_PREV_RANGE_E:g} E or the 09:15 candle > {SKIP_FIRST_BAR_E:g} E")
    if now.weekday() >= 5:
        log("weekend; nothing to do")
        return 0
    state = load_state()
    if state.get("day") != str(today):
        if state.get("position"):
            log(f"position from {state['day']} still in state (MIS is squared off by the broker); dropping it")
        state.update(day=str(today), done=False, position=None)
        state.setdefault("closed", [])
        save_state(state)
    strangle = threading.Thread(target=strangle_thread, args=(state, today), name="strangle", daemon=True)
    strangle.start()
    cut = threading.Thread(target=cut_thread, args=(state, today), name="cut", daemon=True)
    cut.start()
    try:
        if state["position"]:
            state["position"].setdefault("live", False)
            for leg in LEGS:
                state["position"].setdefault(f"{leg}_qty", state["position"].get("qty", 0))
            log("resuming today's open straddle")
            manage(client, state, today)
        elif not state["done"]:
            if not wait_for_entry(client, state, today):
                return 0
            if datetime.now(IST).time() > LATEST_ENTRY:
                log(f"started after {LATEST_ENTRY:%H:%M}; the rule enters at {ENTRY_AT:%H:%M}, no trade today")
                state["done"] = True
                save_state(state)
            else:
                enter(client, state, today)
                if state["position"]:
                    manage(client, state, today)
        else:
            log("today's trade is already done")
        summary(state)
        shadow_run(client, state, today)
        shadow_summary(state)
        for t in (strangle, cut):
            while t.is_alive() and not _shutdown:
                t.join(timeout=POLL_SECONDS)
    finally:
        save_state(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

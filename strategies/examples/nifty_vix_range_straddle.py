"""NIFTY intraday short ATM straddle on the 09:20 VIX expected range. PAPER only.

Rule (user, 2026-12-06):
    1. At 09:20 (the 09:15 candle has closed): E = today's 09:15 NIFTY open x India VIX / 100 / sqrt(252),
       the VIX-implied 1-sd day move. Range = open +/- RANGE_E x E.
    2. Sell 1 lot ATM CE + 1 lot ATM PE, nearest weekly expiry (today's own expiry included).
    3. Exit both legs when the FIRST of these happens:
         a. NIFTY trades outside the range (index LTP polled every POLL_SECONDS),
         b. the combined LTP of the two legs at a 5m candle close is >= (1 + PREMIUM_STOP) x the
            combined LTP at entry,
         c. 15:15.
    No VIX filter. Day filter (added 2026-12-06 after the October 2026 losses), skip the day when
         - yesterday's NIFTY high-low range > SKIP_PREV_RANGE_E x today's E (volatility clusters), or
         - today's 09:15-09:20 candle high-low > SKIP_FIRST_BAR_E x E (an active day from the open).

PAPER: nothing is sent. Fills are the real book: sell at the BID on entry, buy back at the ASK on exit,
so the logged P&L carries the real spread. Each 5 minutes while open the real CE / PE bid, ask and LTP
go to strategies/state/vix_straddle_quotes.csv, so the backtest's modelled premiums can be checked.

Why paper: there is no option history, so the backtest (backtesting/vix_straddle/straddle_bt.py,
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

STRATEGY_TAG = "NIFTY_VIX_RANGE_STRADDLE"
UNDERLYING = "NIFTY"
INDEX_EXCHANGE = "NSE_INDEX"
FO_EXCHANGE = "NFO"
TRADE_LIVE = False                  # PAPER: this script never sends an order
LOTS = 1

RANGE_E = 1.0                       # range stop: NIFTY outside open +/- RANGE_E x E
PREMIUM_STOP = 0.25                 # premium stop: combined LTP >= (1 + this) x entry combined LTP
SKIP_PREV_RANGE_E = 1.6             # skip the day if yesterday's high-low > this x today's E
SKIP_FIRST_BAR_E = 0.4              # skip the day if the 09:15 candle's high-low > this x E
ENTRY_AT = dtime(9, 20)             # entry right after the 09:15 candle closes
LATEST_ENTRY = dtime(9, 25)         # started later than this: no trade today (the backtest enters at 09:20)
SQUARE_OFF = dtime(15, 15)
BAR_MINUTES = 5
BAR_DELAY = 8                       # seconds after a candle closes before acting on it
POLL_SECONDS = 2
END_OF_DAY = dtime(15, 20)

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "vix_straddle.json"
QUOTES_FILE = STATE_DIR / "vix_straddle_quotes.csv"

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


def sleep_until(t: datetime) -> bool:
    while not _shutdown:
        left = (t - datetime.now(IST)).total_seconds()
        if left <= 0:
            return True
        time.sleep(min(15.0, left))
    return False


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


def log_quotes(stamp: datetime, spot: float | None, ce: dict, pe: dict, why: str) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        new = not QUOTES_FILE.exists()
        with QUOTES_FILE.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "event", "spot", "ce_bid", "ce_ask", "ce_ltp", "pe_bid", "pe_ask", "pe_ltp"])
            w.writerow([stamp.isoformat(timespec="seconds"), why, spot, ce.get("bid"), ce.get("ask"),
                        ce.get("ltp"), pe.get("bid"), pe.get("ask"), pe.get("ltp")])
    except OSError as exc:
        log(f"quotes CSV write failed: {exc!r}")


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
# TRADE (paper)
# =============================================================================

def enter(client, state, today: date) -> None:
    state["done"] = True
    save_state(state)
    vix = quote(client, "INDIAVIX", INDEX_EXCHANGE).get("ltp")
    ctx = day_context(client, today)
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    if not vix or not ctx or not spot:
        log(f"no trade today: VIX {vix}, day context {ctx}, spot {spot}")
        return
    vix, day_open, spot = float(vix), ctx["open"], float(spot)
    e = expected_move(day_open, vix)
    lo, hi = day_open - RANGE_E * e, day_open + RANGE_E * e
    why = skip_reason(ctx["prev_range"], ctx["first_bar"], e)
    log(f"EXPECTED RANGE: VIX {vix:.2f}, open {day_open:.2f}, E {e:.0f} pts, range {lo:.0f} - {hi:.0f} "
        f"({RANGE_E:g} E); yesterday ({ctx['prev_day']}) range {ctx['prev_range']:.0f} pts = "
        f"{ctx['prev_range'] / e:.2f} E, 09:15 candle {ctx['first_bar']:.0f} pts = {ctx['first_bar'] / e:.2f} E")
    if why:
        log(f"DAY FILTER: no straddle today, {why}")
        state["skipped"] = state.get("skipped", []) + [{"day": str(today), "vix": vix, "E": e, "why": why}]
        save_state(state)
        return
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
    expiry_day = datetime.strptime(expiry, "%d%b%y").date() == today
    state["position"] = {
        "opened": datetime.now(IST).isoformat(timespec="seconds"), "vix": vix, "open": day_open, "E": e,
        "lo": lo, "hi": hi, "spot_in": spot, "prev_range": ctx["prev_range"], "first_bar": ctx["first_bar"], "expiry": expiry, "expiry_day": expiry_day, "qty": qty,
        "ce": legs["CE"]["symbol"], "pe": legs["PE"]["symbol"],
        "ce_in": ce["bid"], "pe_in": pe["bid"], "ltp_in": ce["ltp"] + pe["ltp"],
        "spread_in": (ce["ask"] or ce["bid"]) - ce["bid"] + (pe["ask"] or pe["bid"]) - pe["bid"],
    }
    save_state(state)
    p = state["position"]
    log_quotes(datetime.now(IST), spot, ce, pe, "entry")
    log(f"PAPER SELL straddle {expiry}{' (expiry day)' if expiry_day else ''}: {p['ce']} at the bid "
        f"{ce['bid']:.2f} (ask {ce.get('ask')}, ltp {ce['ltp']:.2f}) + {p['pe']} at the bid {pe['bid']:.2f} "
        f"(ask {pe.get('ask')}, ltp {pe['ltp']:.2f}) x{qty}; NIFTY {spot:.2f}; combined ltp "
        f"{p['ltp_in']:.2f}, premium stop at {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}; exit {SQUARE_OFF:%H:%M}")


def leave(client, state, why: str) -> bool:
    p = state["position"]
    ce, pe = book(client, p["ce"]), book(client, p["pe"])
    ce_out, pe_out = ce.get("ask") or ce.get("ltp"), pe.get("ask") or pe.get("ltp")
    if not (ce_out and pe_out):
        log(f"exit ({why}): no option price yet, retrying")
        return False
    spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
    rs = ((p["ce_in"] - ce_out) + (p["pe_in"] - pe_out)) * p["qty"]
    rs_ltp = (p["ltp_in"] - (ce.get("ltp") or ce_out) - (pe.get("ltp") or pe_out)) * p["qty"]
    log_quotes(datetime.now(IST), spot, ce, pe, f"exit: {why}")
    state["closed"].append({**p, "closed": datetime.now(IST).isoformat(timespec="seconds"), "why": why,
                            "spot_out": spot, "ce_out": ce_out, "pe_out": pe_out, "rs": rs, "rs_ltp": rs_ltp})
    state["position"] = None
    save_state(state)
    log(f"PAPER BUY BACK straddle ({why}): {p['ce']} at the ask {ce_out:.2f}, {p['pe']} at the ask {pe_out:.2f}; "
        f"NIFTY {spot}; Rs {rs:+,.0f} at bid/ask, Rs {rs_ltp:+,.0f} at LTP (before charges)")
    return True


def summary(state) -> None:
    tot = state.get("closed", [])
    if not tot:
        log("no trades yet")
        return
    net = [t["rs"] for t in tot]
    w, lo = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    log(f"trades so far {len(tot)}: win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
        f"PF {w / lo if lo else float('inf'):.2f}, Rs {sum(net):+,.0f} at bid/ask, "
        f"Rs {sum(t['rs_ltp'] for t in tot):+,.0f} at LTP (before charges, about Rs 150-250 a day)")


# =============================================================================
# MAIN LOOP
# =============================================================================

def manage(client, state, today: date) -> None:
    """Watch the open straddle until a stop or 15:15."""
    p = state["position"]
    log(f"watching: range {p['lo']:.0f} - {p['hi']:.0f}, premium stop {(1 + PREMIUM_STOP) * p['ltp_in']:.2f}")
    last_bar = None
    while not _shutdown and state["position"]:
        now = datetime.now(IST)
        if now >= at(today, SQUARE_OFF):
            if leave(client, state, "15:15 exit"):
                break
            time.sleep(POLL_SECONDS)
            continue
        spot = quote(client, UNDERLYING, INDEX_EXCHANGE).get("ltp")
        if spot and range_broken(float(spot), p["lo"], p["hi"]):
            if leave(client, state, f"range stop: NIFTY {float(spot):.2f} outside {p['lo']:.0f} - {p['hi']:.0f}"):
                break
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
                if premium_stop_hit(comb, p["ltp_in"]) and leave(
                        client, state, f"premium stop: combined ltp {comb:.2f} >= "
                                       f"{(1 + PREMIUM_STOP) * p['ltp_in']:.2f}"):
                    break
        time.sleep(POLL_SECONDS)


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    now = datetime.now(IST)
    today = now.date()
    log(f"{STRATEGY_TAG} starting, PAPER - no order is sent: sell ATM CE + PE (nearest weekly) at "
        f"{ENTRY_AT:%H:%M}; exit on NIFTY outside 09:15 open +/- {RANGE_E:g} x E (E = open x VIX / 100 / "
        f"sqrt(252)), combined premium +{PREMIUM_STOP:.0%}, or {SQUARE_OFF:%H:%M}; {LOTS} lot; skip the day if "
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
    try:
        if state["position"]:
            log("resuming today's open straddle")
            manage(client, state, today)
        elif not state["done"]:
            if not sleep_until(at(today, ENTRY_AT) + timedelta(seconds=BAR_DELAY)):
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
    finally:
        save_state(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

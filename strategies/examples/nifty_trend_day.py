"""NIFTY trend-day momentum: follow the first big move away from the 09:15 open, hold to 15:15.

PAPER by default (TRADE_LIVE = False): the signal, the index entry/stop/exit and the
100-pt ITM weekly option the live version would trade are all logged with prices, and
nothing is sent. Designed to run beside the live NIFTY 2-candle strategy (they share
only ~29% of trading days).

Built 2026-12-05 from backtesting/index_intraday/trend_day.py (NIFTY k0.7, stop 0.4 ATR,
no target, window 10:45-14:00), chosen on 2016-2023 and checked on 2024-2026.

Rule (one trade a day at most), on NIFTY 50 SPOT 5-minute candles:
    1. ATR = the average daily high-low of the previous 14 sessions (09:15-15:15 candles).
    2. Watch the 5m candles that CLOSE from 10:45 to 14:00. The first one whose close is
       at least 0.7 x ATR away from today's 09:15 open is the signal: above the open ->
       LONG, below -> SHORT. If no candle gets there, no trade today.
    3. Enter at market right after the signal candle closes (the backtest uses the next
       candle's open). Options: buy the 100-pt ITM CE for a long, PE for a short, nearest
       weekly expiry after today (same as the live 2-candle script).
    4. Stop: 0.4 x ATR from the index entry, on the NIFTY index price, polled every
       STOP_POLL_SECONDS; exit at market when touched. No target, no trailing.
    5. Exit at market at 15:15 if the stop was not hit.

Backtest, NIFTY 50 spot 5m, cost 3 index points a trade, per lot in index points:

                            trades  per week  win%   PF
    2016-10..2023 (chosen)    557     1.48     48   1.39
    2024..2026-11 (checked)   249     1.67     52   1.50
    all                       806     1.53     50   1.43   +8,953 pts, max DD 722 pts

    Weak years: 2017 (-180 pts) and 2023 (+57). 90% of 320 nearby settings (move 0.3-0.7,
    stop 0.2-0.5, targets, windows) were profitable in both periods.
    With the live 2-candle: 139 shared days of 806, 85% same direction; daily P&L
    correlation 0.26. Both together 2.5 trades/week, PF 1.55, +16,397 pts.
    Not modelled: option time decay and spreads (index points only).

Second paper book, QUALITY (added 2026-12-06): the same signal, entry and exit, but the
trade only counts in this book when India VIX >= QUALITY_VIX_MIN (12) at the signal AND
atr_rel >= QUALITY_ATR_REL_MIN (0.9), where atr_rel = 14-day ATR / 60-day ATR (is the
market moving at least as much as usual). Both books are logged side by side; the plain
book still takes every signal. Source: backtesting/index_intraday/trend_day_filters.py.

                     plain book                      quality book
    2025         88 tr  win 53  PF 1.34  +864 pts   39 tr  win 49  PF 1.45  +633 pts
    2026 (-12-03) 87 tr  win 52  PF 1.52 +1468 pts   43 tr  win 61  PF 2.53 +1875 pts, DD 227 vs 722
    2016-2023   614 tr        PF 1.42 +5651 pts   339 tr        PF 1.49 +3994 pts
    The trades it removes made money in 8 of 11 years (about +2,085 pts since 2016), and
    the 0.9 cutoff is a narrow peak, so this is a paper test of a recent effect: compare
    the two books after 30-40 trades before switching.

Third paper book, TREND (added 2026-12-11): the same signal, entry and exit, but the trade only counts
in this book when it does not go strongly against the 20-day average: side x (entry - SMA20) / ATR >
TREND_MIN_ATR (-1), where SMA20 = mean of the last 20 session closes before today. Record keeping only:
the plain book still takes every signal.

    index points, 3-pt cost   plain book                          trend book
    2016-2023                 614 tr  win 49  PF 1.42  +5651 pts  424 tr  win 51  PF 1.60  +5226 pts
    2024..2026-12-09          257 tr  win 52  PF 1.49  +4062 pts  195 tr  win 55  PF 1.66  +3962 pts
    The 252 trades it removes made +525 pts (PF 1.07). SMA lengths 10-50 and BANKNIFTY agree, but it was
    picked from about 20 entry features, and max DD is no better (742 vs 722 pts): compare the books after
    30-40 trades before switching.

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

STRATEGY_TAG = "NIFTY_TREND_DAY"
UNDERLYING = "NIFTY"
INDEX_EXCHANGE = "NSE_INDEX"
FO_EXCHANGE = "NFO"
PRODUCT = "MIS"
TRADE_LIVE = False                  # PAPER until the user switches this on
LOTS = 1
ITM_POINTS = 100                    # option strike this far in the money (CE below ATM, PE above)

MOVE_ATR = 0.7                      # move from the 09:15 open that triggers, in ATRs
STOP_ATR = 0.4                      # stop distance from the index entry, in ATRs
ATR_DAYS = 14
COST_PTS = 3.0                      # backtest cost a trade, index points (for the summary)

# QUALITY paper book (see the module docstring): counts a trade only when both hold.
QUALITY_VIX_MIN = 12.0              # India VIX at the signal
QUALITY_ATR_REL_MIN = 0.9           # ATR_DAYS ATR / ATR_LONG_DAYS ATR
ATR_LONG_DAYS = 60

# TREND paper book (see the module docstring): counts a trade only when it is not far against the average.
TREND_SMA_DAYS = 20                 # sessions in the average of daily closes
TREND_MIN_ATR = -1.0                # least side x (entry - SMA) in ATRs
LONG_HISTORY_DAYS = 110             # calendar days of 5m history for the 60-session ATR (read once a day)

SESSION_OPEN = dtime(9, 15)
WINDOW_START = dtime(10, 45)        # first signal-candle CLOSE time
WINDOW_END = dtime(14, 0)           # last signal-candle CLOSE time
SQUARE_OFF = dtime(15, 15)
BAR_MINUTES = 5
BAR_DELAY = 8                       # seconds after a candle closes before reading it
HISTORY_DAYS = 30                   # calendar days of 5m history (14 sessions + today)
STOP_POLL_SECONDS = 2
HISTORY_PACE = 0.6

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "nifty_trend_day.json"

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


# =============================================================================
# PURE LOGIC  (shared with backtesting/index_intraday/check_trend_day_logic.py)
# =============================================================================

def session_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Candles that start 09:15..15:10 (the 09:15-15:15 session the backtest uses)."""
    t = frame.index.hour * 60 + frame.index.minute
    return frame[(t >= 555) & (t < 915)]


def atr_before(frame: pd.DataFrame, today: date) -> float | None:
    """Mean daily high-low of the last ATR_DAYS sessions before today, or None."""
    prev = session_bars(frame)
    prev = prev[prev.index.date < today]
    rng = prev.groupby(prev.index.date).agg(h=("high", "max"), l=("low", "min"))
    if len(rng) < ATR_DAYS:
        return None
    return float((rng["h"] - rng["l"]).iloc[-ATR_DAYS:].mean())


def atr_ratio(frame: pd.DataFrame, today: date) -> float | None:
    """ATR_DAYS ATR / ATR_LONG_DAYS ATR (daily high-low means) before today, or None."""
    prev = session_bars(frame)
    prev = prev[prev.index.date < today]
    rng = prev.groupby(prev.index.date).agg(h=("high", "max"), l=("low", "min"))
    if len(rng) < ATR_LONG_DAYS:
        return None
    r = rng["h"] - rng["l"]
    return float(r.iloc[-ATR_DAYS:].mean() / r.iloc[-ATR_LONG_DAYS:].mean())


def quality_pass(vix: float | None, atr_rel: float | None) -> bool:
    """True when the trade belongs in the QUALITY book (unknown inputs fail)."""
    return (vix is not None and atr_rel is not None
            and vix >= QUALITY_VIX_MIN and atr_rel >= QUALITY_ATR_REL_MIN)


def merge_bars(older: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Both candle frames as one; where they overlap the recent one wins."""
    parts = [f for f in (older, recent) if not f.empty]
    if not parts:
        return pd.DataFrame()
    both = pd.concat(parts)
    return both[~both.index.duplicated(keep="last")].sort_index()


def sma_before(frame: pd.DataFrame, today: date) -> float | None:
    """Mean of the last TREND_SMA_DAYS session closes before today, or None."""
    if frame.empty:
        return None
    prev = session_bars(frame)
    prev = prev[prev.index.date < today]
    closes = prev["close"].groupby(prev.index.date).last()
    if len(closes) < TREND_SMA_DAYS:
        return None
    return float(closes.iloc[-TREND_SMA_DAYS:].mean())


def trend_distance(entry: float, side: int, atr: float, sma: float | None) -> float | None:
    """How far the entry is past the SMA in the trade's direction, in ATRs (negative = against it)."""
    return None if sma is None else side * (entry - sma) / atr


def trend_pass(dist: float | None) -> bool:
    """True when the trade belongs in the TREND book (an unknown average fails)."""
    return dist is not None and dist > TREND_MIN_ATR


def first_signal(today_bars: pd.DataFrame, atr: float) -> tuple[pd.Timestamp, int, float] | None:
    """First candle closing in the window with |close - 09:15 open| >= MOVE_ATR x ATR.

    Returns (candle start, side, close) or None. today_bars must hold today's completed
    candles from 09:15, indexed by candle start.
    """
    if today_bars.empty:
        return None
    day_open = float(today_bars["open"].iloc[0])
    for ts, row in today_bars.iterrows():
        end = (ts + timedelta(minutes=BAR_MINUTES)).time()
        if end < WINDOW_START:
            continue
        if end > WINDOW_END:
            break
        move = float(row["close"]) - day_open
        if abs(move) >= MOVE_ATR * atr:
            return ts, (1 if move > 0 else -1), float(row["close"])
    return None


def stop_price(entry: float, side: int, atr: float) -> float:
    return entry - side * STOP_ATR * atr


# =============================================================================
# MARKET DATA AND OPTIONS
# =============================================================================

def fetch_5m(client, days: int = HISTORY_DAYS) -> pd.DataFrame:
    today = datetime.now(IST).date()
    for attempt in range(1, 4):
        try:
            res = client.history(symbol=UNDERLYING, exchange=INDEX_EXCHANGE, interval="5m",
                                 start_date=str(today - timedelta(days=days)), end_date=str(today))
        except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
            log(f"history raised {exc!r}")
            res = None
        if isinstance(res, pd.DataFrame) and not res.empty:
            res = res[~res.index.duplicated(keep="last")].sort_index()
            res.index = pd.to_datetime(res.index)
            res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
            return res
        time.sleep(HISTORY_PACE * 2 ** attempt)
    log("NIFTY 5m history: no bars")
    return pd.DataFrame()


def quote_ltp(client, symbol: str, exchange: str) -> float | None:
    try:
        q = client.quotes(symbol=symbol, exchange=exchange)
    except Exception as exc:  # noqa: BLE001
        log(f"quote {symbol} raised {exc!r}")
        return None
    if ok(q) and q.get("data", {}).get("ltp"):
        return float(q["data"]["ltp"])
    return None


def read_vix(client) -> float | None:
    """India VIX right now (same read as the live NIFTY 2-candle gate), or None."""
    try:
        q = client.quotes(symbol="INDIAVIX", exchange=INDEX_EXCHANGE)
    except Exception as exc:  # noqa: BLE001
        log(f"VIX quote raised {exc!r}")
        return None
    if not ok(q):
        log(f"VIX quote failed: {q}")
        return None
    d = q.get("data") or {}
    return float(d.get("ltp") or d.get("prev_close") or 0) or None


EXPECTED_RANGE_AT = dtime(9, 20)     # log the VIX-implied day range once (info only)
_RANGE_LOGGED_DAY = None


def log_expected_range(client, day) -> None:
    """Log today's VIX-implied index range once. Information only: no rule reads it.

    1-sd day move = price x India VIX / 100 / sqrt(252). 2016-26 NIFTY: the high-low range is
    about 1x on a typical day and stays within 2x on ~95% of days. A "skip if the target is
    outside this range" filter was backtested on 2026-12-06 and did not help, so it is not used.
    """
    global _RANGE_LOGGED_DAY
    _RANGE_LOGGED_DAY = day
    vix = read_vix(client)
    try:
        q = client.quotes(symbol=UNDERLYING, exchange=INDEX_EXCHANGE)
    except Exception as exc:  # noqa: BLE001 - information only, never stops the strategy
        log(f"expected range: index quote raised {exc!r}")
        return
    if not vix or not ok(q):
        log(f"expected range: not available (VIX {vix}, index quote {q})")
        return
    d = q.get("data") or {}
    base = float(d.get("open") or 0) or float(d.get("ltp") or 0)
    if not base:
        log("expected range: no index open price")
        return
    e = base * vix / 100 / 252 ** 0.5
    log(f"EXPECTED RANGE (info only): VIX {vix:.2f}, {UNDERLYING} open {base:.2f}, "
        f"1-sd day move {e:.0f} pts; open +/- 1x {base - e:.0f} - {base + e:.0f}, "
        f"+/- 2x {base - 2 * e:.0f} - {base + 2 * e:.0f} "
        f"(day range ~1x typical, within 2x on ~95% of days)")


def nearest_weekly(client) -> str | None:
    """Nearest NIFTY option expiry AFTER today, as 'DDMMMYY' (today's expiry is skipped)."""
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
    return None


def resolve_option(client, side: int) -> dict | None:
    """The ITM_POINTS in-the-money weekly option for the side: CE for long, PE for short."""
    expiry = nearest_weekly(client)
    if expiry is None:
        return None
    opt = "CE" if side > 0 else "PE"
    try:
        r = client.optionsymbol(underlying=UNDERLYING, exchange=INDEX_EXCHANGE, expiry_date=expiry,
                                offset="ATM", option_type=opt)
    except Exception as exc:  # noqa: BLE001
        log(f"optionsymbol raised {exc!r}")
        return None
    if not ok(r):
        log(f"optionsymbol {opt} failed: {r}")
        return None
    prefix = f"{UNDERLYING}{expiry}"
    try:
        atm = float(r["symbol"][len(prefix):-2])
    except (KeyError, ValueError):
        log(f"cannot read the strike from {r.get('symbol')}")
        return None
    strike = atm - ITM_POINTS if opt == "CE" else atm + ITM_POINTS
    symbol = f"{prefix}{strike:g}{opt}"
    s = client.symbol(symbol=symbol, exchange=FO_EXCHANGE)
    if not ok(s):
        log(f"{symbol} is not listed: {s}")
        return None
    return {"symbol": symbol, "lotsize": int(r.get("lotsize") or s["data"]["lotsize"])}


def option_order(client, symbol: str, action: str, qty: int, why: str) -> float | None:
    """Live market order on the option; returns the average fill (or LTP) or None."""
    px = quote_ltp(client, symbol, FO_EXCHANGE)
    try:
        r = client.placeorder(strategy=STRATEGY_TAG, symbol=symbol, exchange=FO_EXCHANGE, action=action,
                              price_type="MARKET", product=PRODUCT, quantity=str(qty))
    except Exception as exc:  # noqa: BLE001
        log(f"LIVE {action} {symbol} raised {exc!r}")
        return None
    if not ok(r):
        log(f"LIVE {action} {symbol} rejected: {r}")
        return None
    oid = r.get("orderid")
    for _ in range(10):
        time.sleep(1)
        try:
            st = client.orderstatus(order_id=oid, strategy=STRATEGY_TAG)
        except Exception as exc:  # noqa: BLE001
            log(f"orderstatus raised {exc!r}")
            continue
        d = st.get("data", {}) if ok(st) else {}
        if str(d.get("order_status", "")).lower() == "complete":
            px = float(d.get("average_price") or px or 0) or px
            break
    log(f"LIVE {action} {qty} {symbol} order {oid} ~{px} ({why})")
    return px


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

def enter(client, state, side: int, atr: float, atr_rel: float | None, why: str,
          sma: float | None = None) -> None:
    spot = quote_ltp(client, UNDERLYING, INDEX_EXCHANGE)
    if spot is None:
        log("entry skipped: no NIFTY price")
        return
    opt = resolve_option(client, side)
    opt_px = None
    qty = 0
    if opt:
        qty = LOTS * opt["lotsize"]
        if TRADE_LIVE:
            opt_px = option_order(client, opt["symbol"], "BUY", qty, why)
            if opt_px is None:
                log("live option entry failed; no trade today")
                return
        else:
            opt_px = quote_ltp(client, opt["symbol"], FO_EXCHANGE)
    elif TRADE_LIVE:
        log("live entry skipped: option could not be resolved")
        return
    vix = read_vix(client)
    quality = quality_pass(vix, atr_rel)
    dist = trend_distance(spot, side, atr, sma)
    trend = trend_pass(dist)
    state["position"] = {"side": side, "entry": spot, "stop": stop_price(spot, side, atr), "atr": atr,
                         "vix": vix, "atr_rel": atr_rel, "quality": quality,
                         "sma": sma, "sma_dist": dist, "trend": trend,
                         "opened": datetime.now(IST).isoformat(timespec="seconds"),
                         "option": opt["symbol"] if opt else None, "qty": qty, "opt_entry": opt_px}
    save_state(state)
    p = state["position"]
    log(f"{'LIVE' if TRADE_LIVE else 'PAPER'} OPEN {'LONG' if side > 0 else 'SHORT'} NIFTY @ {spot:.2f} ({why}); "
        f"stop {p['stop']:.2f} ({STOP_ATR * atr:.1f} pts); option {p['option']} x{qty} @ {opt_px}; exit 15:15")
    log(f"QUALITY book: {'TAKES' if quality else 'SKIPS'} this trade (VIX {vix if vix is None else round(vix, 2)} "
        f"vs >= {QUALITY_VIX_MIN:g}, atr_rel {atr_rel if atr_rel is None else round(atr_rel, 3)} "
        f"vs >= {QUALITY_ATR_REL_MIN:g})")
    log(f"TREND book: {'TAKES' if trend else 'SKIPS'} this trade (SMA{TREND_SMA_DAYS} "
        f"{sma if sma is None else round(sma, 2)}, entry {dist if dist is None else round(dist, 2)} ATR past it in "
        f"the trade's direction vs > {TREND_MIN_ATR:g})")


def leave(client, state, why: str) -> bool:
    p = state["position"]
    spot = quote_ltp(client, UNDERLYING, INDEX_EXCHANGE)
    if spot is None:
        log("exit: no NIFTY price yet, retrying")
        return False
    opt_px = None
    if p["option"]:
        if TRADE_LIVE:
            opt_px = option_order(client, p["option"], "SELL", p["qty"], why)
            if opt_px is None:
                log("live option exit failed; retrying")
                return False
        else:
            opt_px = quote_ltp(client, p["option"], FO_EXCHANGE)
    pts = p["side"] * (spot - p["entry"])
    prem = (opt_px - p["opt_entry"]) * p["qty"] if (opt_px is not None and p["opt_entry"] is not None) else None
    state["closed"].append({"day": state["day"], "side": p["side"], "entry": p["entry"], "exit": spot,
                            "pts": pts, "net_pts": pts - COST_PTS, "option": p["option"],
                            "opt_entry": p["opt_entry"], "opt_exit": opt_px, "premium_rs": prem, "why": why,
                            "vix": p.get("vix"), "atr_rel": p.get("atr_rel"), "quality": p.get("quality", False),
                            "sma": p.get("sma"), "sma_dist": p.get("sma_dist"), "trend": p.get("trend", False),
                            "opened": p["opened"], "closed": datetime.now(IST).isoformat(timespec="seconds")})
    state["position"] = None
    save_state(state)
    log(f"{'LIVE' if TRADE_LIVE else 'PAPER'} CLOSE {'LONG' if p['side'] > 0 else 'SHORT'} NIFTY @ {spot:.2f} ({why}): "
        f"{pts:+.1f} index pts ({pts - COST_PTS:+.1f} after {COST_PTS:g}); option {p['option']} "
        f"{p['opt_entry']} -> {opt_px}" + (f" = Rs {prem:+,.0f} before charges" if prem is not None else "")
        + f"; QUALITY book {'counts it' if p.get('quality') else 'skipped it'}"
        + f"; TREND book {'counts it' if p.get('trend') else 'skipped it'}")
    return True


def summary(state) -> None:
    if not state["closed"]:
        log("no trades yet")
        return
    book_summary("PLAIN", state["closed"])
    book_summary("QUALITY", [t for t in state["closed"] if t.get("quality")])
    book_summary("TREND", [t for t in state["closed"] if t.get("trend")])


def book_summary(name: str, tot: list) -> None:
    if not tot:
        log(f"{name} book: no trades yet")
        return
    net = [t["net_pts"] for t in tot]
    w, lo = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    prem = [t["premium_rs"] for t in tot if t.get("premium_rs") is not None]
    log(f"{name} book, trades so far {len(tot)}: win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
        f"PF {w / lo if lo else float('inf'):.2f}, {sum(net):+.0f} net index pts; "
        f"option P&L Rs {sum(prem):+,.0f} over {len(prem)} trades (before charges)")


def sleep_until(t: datetime) -> bool:
    while not _shutdown:
        left = (t - datetime.now(IST)).total_seconds()
        if left <= 0:
            return True
        time.sleep(min(15.0, left))
    return False


def manage(client, state, today: date) -> None:
    """Watch the stop on the index price until it hits or 15:15."""
    sq = at(today, SQUARE_OFF)
    while state["position"] and not _shutdown:
        p = state["position"]
        if datetime.now(IST) >= sq:
            if not leave(client, state, "15:15 exit"):
                time.sleep(5)
            continue
        spot = quote_ltp(client, UNDERLYING, INDEX_EXCHANGE)
        if spot is not None and ((p["side"] > 0 and spot <= p["stop"]) or (p["side"] < 0 and spot >= p["stop"])):
            if not leave(client, state, f"stop {p['stop']:.2f} (NIFTY {spot:.2f})"):
                time.sleep(5)
            continue
        time.sleep(STOP_POLL_SECONDS)


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    now = datetime.now(IST)
    today = now.date()
    log(f"{STRATEGY_TAG} starting, {'LIVE' if TRADE_LIVE else 'PAPER - no order is sent'}: first 5m close "
        f"{WINDOW_START:%H:%M}-{WINDOW_END:%H:%M} at >= {MOVE_ATR:g} x ATR{ATR_DAYS} from the 09:15 open, "
        f"go with it, stop {STOP_ATR:g} ATR, exit {SQUARE_OFF:%H:%M}, {LOTS} lot {ITM_POINTS}-pt ITM option")
    if now.weekday() >= 5:
        log("weekend; nothing to do")
        return 0
    state = load_state()
    if state.get("day") != str(today):
        if state.get("position"):
            log(f"position from {state['day']} still in state (MIS is squared off by the broker); dropping it")
        state.update(day=str(today), done=False, position=None)
        save_state(state)
    try:
        if state["position"]:
            log("resuming today's open position")
            manage(client, state, today)
        if state["done"]:
            log("today's trade is already done")
            summary(state)
            return 0
        if sleep_until(at(today, EXPECTED_RANGE_AT) + timedelta(seconds=BAR_DELAY)):
            log_expected_range(client, today)
        # wait for the first candle that can close inside the window
        if not sleep_until(at(today, WINDOW_START) + timedelta(seconds=BAR_DELAY)):
            return 0
        atr = None
        long_frame = fetch_5m(client, LONG_HISTORY_DAYS)
        atr_rel = atr_ratio(long_frame, today) if not long_frame.empty else None
        # the long request can drop a session (30 Nov 2026 did), so the 30-day one fills the recent days
        sma = sma_before(merge_bars(long_frame, fetch_5m(client)), today)
        log(f"SMA{TREND_SMA_DAYS} {sma if sma is None else round(sma, 2)}; TREND book skips trades more than "
            f"{-TREND_MIN_ATR:g} ATR against it")
        log(f"atr_rel (ATR{ATR_DAYS} / ATR{ATR_LONG_DAYS}) {atr_rel if atr_rel is None else round(atr_rel, 3)}; "
            f"QUALITY book needs >= {QUALITY_ATR_REL_MIN:g} and VIX >= {QUALITY_VIX_MIN:g}")
        last_end = at(today, WINDOW_END) + timedelta(seconds=BAR_DELAY)
        while not _shutdown and datetime.now(IST) <= last_end + timedelta(minutes=BAR_MINUTES):
            frame = fetch_5m(client)
            if not frame.empty:
                if atr is None:
                    atr = atr_before(frame, today)
                    if atr is None:
                        log("not enough history for the 14-day ATR; no trade today")
                        break
                    log(f"ATR{ATR_DAYS} {atr:.1f} pts; trigger {MOVE_ATR * atr:.1f} pts from the open, "
                        f"stop {STOP_ATR * atr:.1f} pts")
                now = datetime.now(IST)
                bars = session_bars(frame)
                bars = bars[(bars.index.date == today)
                            & (bars.index + timedelta(minutes=BAR_MINUTES) <= now - timedelta(seconds=BAR_DELAY))]
                sig = first_signal(bars, atr)
                if sig is not None:
                    ts, side, close = sig
                    state["done"] = True
                    save_state(state)
                    sig_end = ts + timedelta(minutes=BAR_MINUTES)
                    move = close - float(bars["open"].iloc[0])
                    why = (f"{'up' if side > 0 else 'down'} {abs(move):.1f} pts = {abs(move) / atr:.2f} ATR "
                           f"by the {sig_end:%H:%M} close")
                    if bars.index[-1] != ts:
                        log(f"signal candle {sig_end:%H:%M} was missed (started late or a data gap); "
                            f"no trade today ({why})")
                    else:
                        enter(client, state, side, atr, atr_rel, why, sma)
                        manage(client, state, today)
                    break
                if bars.index.size and (bars.index[-1] + timedelta(minutes=BAR_MINUTES)).time() >= WINDOW_END:
                    log(f"no {MOVE_ATR:g} ATR move by {WINDOW_END:%H:%M}; no trade today "
                        f"(open {float(bars['open'].iloc[0]):.2f}, last close {float(bars['close'].iloc[-1]):.2f})")
                    state["done"] = True
                    save_state(state)
                    break
            # sleep to the next candle close
            n = datetime.now(IST)
            m = (n.hour * 60 + n.minute) // BAR_MINUTES * BAR_MINUTES + BAR_MINUTES
            nxt = datetime.combine(today, dtime(m // 60, m % 60), tzinfo=IST) + timedelta(seconds=BAR_DELAY)
            if not sleep_until(nxt):
                break
        summary(state)
    finally:
        save_state(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

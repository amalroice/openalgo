"""Afternoon momentum on NIFTY NEXT 50 and NIFTY MIDCAP SELECT: follow the first big move from the open
after noon, hold to 15:15. One PAPER book per index, ATM monthly options, real-spread logging.

PAPER only (TRADE_LIVE = False): nothing is sent. The point of this paper run is twofold:
  1. log the rule's signals and the ATM option's real BID / ASK at entry and exit (paper fills at the
     ask on entry and the bid on exit, so the logged option P&L carries the real spread), and
  2. measure the option chains' and futures' bid-ask spreads all day (SPREAD_LOG_MINUTES), because the
     backtest edge is only ~0.07% of the index a trade and these chains are thin.

Built 2026-12-06 from backtesting/new_indices/ (search.py, candidate.py, monthwise.py).

Rule, per index, at most one trade a day, on the index SPOT 5-minute candles:
    1. ATR = the average daily high-low of the previous 14 sessions (09:15-15:15 candles).
    2. Watch the 5m candles that CLOSE from 12:00 to 15:00. The first whose close is at least
       0.5 x ATR away from today's 09:15 open is the signal: above -> LONG (buy the ATM CE),
       below -> SHORT (buy the ATM PE). Nearest MONTHLY expiry after today.
    3. Enter right after the signal candle closes (the backtest uses the next candle's open).
    4. Stop 0.3 x ATR from the index entry, on the index price, polled every STOP_POLL_SECONDS.
       No target, no trail. Exit at 15:15.

Backtest, index spot 5m, cost 0.02% of the entry a trade (index points):
                       train PF           test PF 2024-26   trades/wk  win%
    NIFTYNXT50         1.68 (2016-23)     1.60              2.7        51   PF > 1.48 every year 2016-26
    MIDCPNIFTY         1.53 (2022-23)     1.43              2.8        51   data starts 2022-01
    The same rule works on NIFTY / SENSEX / FINNIFTY (test PF 1.25-1.32); the opposite trade loses
    (PF 0.7-0.8); entering 5-15 minutes late keeps most of it. Smart-money entries (FVG / BOS /
    discount retests) and SMC filters did NOT improve it (combo.py, combo_filter.py).
    ATM option model 2024-01..2026-12 (Black-Scholes, IV = VIX x 1.25), per lot:
                       1% spread a side    3% spread a side
    NIFTYNXT50 (25)    Rs +1.78L           Rs -2.14L
    MIDCPNIFTY (120)   Rs +1.13L           Rs -2.62L
    -> the real spread decides whether this is tradable; that is what this paper run measures.

Liquid strike rule (added 2026-12-11, LIQUID_STRIKE_INDICES = NIFTYNXT50): the option is the strike nearest
    the ATM, within STRIKE_RANGE strikes, with bid and ask both quoted, a spread <= MAX_SPREAD_PCT of mid, at
    least MIN_VOLUME_LOTS traded today, and our quantity on both sides of the top of book. If no strike
    passes, no option is bought: the index signal is still followed on paper (index points only), with no
    option P&L. Why: on 2026-12-11 the plain ATM rule "bought" a 73400 CE at 1550 with the bid at 159.50.

Note on logging: the strategy host captures stdout to log/strategies/, so print() is the logging
channel here (host contract). Spread snapshots also go to strategies/state/afternoon_momentum_spreads.csv.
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

STRATEGY_TAG = "AFTERNOON_MOMENTUM"
INDICES = ("NIFTYNXT50", "MIDCPNIFTY")
INDEX_EXCHANGE = "NSE_INDEX"
FO_EXCHANGE = "NFO"
PRODUCT = "MIS"
TRADE_LIVE = False                  # PAPER: this script never sends an order
LOTS = 1

MOVE_ATR = 0.5                      # move from the 09:15 open that triggers, in ATRs
STOP_ATR = 0.3                      # stop distance from the index entry, in ATRs
ATR_DAYS = 14
LIQUID_STRIKE_INDICES = ("NIFTYNXT50",)  # these buy only a strike that passes the liquidity rule
STRIKE_RANGE = 10                   # strikes searched on each side of the ATM
MAX_SPREAD_PCT = 2.0                # widest bid-ask spread, % of mid (the backtest's 1% a side)
MIN_VOLUME_LOTS = 10                # least lots traded today in that strike
COST_PCT = 0.02                     # backtest cost a trade, % of the entry (for the index summary)

WINDOW_START = dtime(12, 0)         # first signal-candle CLOSE time
WINDOW_END = dtime(15, 0)           # last signal-candle CLOSE time
SQUARE_OFF = dtime(15, 15)
BAR_MINUTES = 5
BAR_DELAY = 8                       # seconds after a candle closes before reading it
HISTORY_DAYS = 30                   # calendar days of 5m history (14 sessions + today)
STOP_POLL_SECONDS = 2
HISTORY_PACE = 0.6

SPREAD_LOG_MINUTES = 15             # spread snapshot cadence (ATM CE / PE + front future, both indices)
SPREAD_START = dtime(9, 20)
SPREAD_END = dtime(15, 25)
END_OF_DAY = dtime(15, 26)

IST = ZoneInfo("Asia/Kolkata")
STATE_DIR = Path(__file__).resolve().parents[1] / "state"   # strategies/state, from any working folder
STATE_FILE = STATE_DIR / "afternoon_momentum.json"
SPREAD_FILE = STATE_DIR / "afternoon_momentum_spreads.csv"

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
# PURE LOGIC  (shared with backtesting/new_indices/check_afternoon_logic.py)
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


def first_signal(today_bars: pd.DataFrame, atr: float) -> tuple[pd.Timestamp, int, float] | None:
    """First candle closing in the window with |close - 09:15 open| >= MOVE_ATR x ATR.

    Returns (candle start, side, close) or None. today_bars: today's completed candles from 09:15.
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
# MARKET DATA, OPTIONS, SPREADS
# =============================================================================

def fetch_5m(client, underlying: str) -> pd.DataFrame:
    today = datetime.now(IST).date()
    for attempt in range(1, 4):
        try:
            res = client.history(symbol=underlying, exchange=INDEX_EXCHANGE, interval="5m",
                                 start_date=str(today - timedelta(days=HISTORY_DAYS)), end_date=str(today))
        except Exception as exc:  # noqa: BLE001 - a blip must not stop the strategy
            log(f"{underlying} history raised {exc!r}")
            res = None
        if isinstance(res, pd.DataFrame) and not res.empty:
            res = res[~res.index.duplicated(keep="last")].sort_index()
            res.index = pd.to_datetime(res.index)
            res.index = res.index.tz_localize(IST) if res.index.tz is None else res.index.tz_convert(IST)
            return res
        time.sleep(HISTORY_PACE * 2 ** attempt)
    log(f"{underlying} 5m history: no bars")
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


def book(client, symbol: str) -> dict:
    """Top of book for an NFO symbol: {'bid', 'ask', 'ltp', 'bid_qty', 'ask_qty', 'volume'} (None if unknown)."""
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
    bid, ask = float(b.get("price") or 0) or None, float(a.get("price") or 0) or None
    return {"bid": bid, "ask": ask, "ltp": float(data.get("ltp") or 0) or None, "bid_qty": b.get("quantity"),
            "ask_qty": a.get("quantity"), "volume": data.get("volume")}


def spread_text(b: dict) -> str:
    if not b.get("bid") or not b.get("ask"):
        return f"ltp {b.get('ltp')} bid {b.get('bid')} ask {b.get('ask')} (one side empty)"
    mid = (b["bid"] + b["ask"]) / 2
    return (f"bid {b['bid']:.2f} x{b['bid_qty']} ask {b['ask']:.2f} x{b['ask_qty']} spread {b['ask'] - b['bid']:.2f} "
            f"= {(b['ask'] - b['bid']) / mid * 100:.2f}% of mid, vol {b.get('volume')}")


def nearest_expiry(client, underlying: str, kind: str) -> str | None:
    """Nearest expiry AFTER today as 'DDMMMYY' (today's expiry is skipped); kind 'options' or 'futures'."""
    try:
        e = client.expiry(symbol=underlying, exchange=FO_EXCHANGE, instrumenttype=kind)
    except Exception as exc:  # noqa: BLE001
        log(f"{underlying} expiry lookup raised {exc!r}")
        return None
    if not ok(e) or not e.get("data"):
        log(f"{underlying} expiry lookup failed: {e}")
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


def atm_option(client, underlying: str, opt: str) -> dict | None:
    """The ATM monthly option ('CE' or 'PE') for the underlying, or None."""
    expiry = nearest_expiry(client, underlying, "options")
    if expiry is None:
        return None
    try:
        r = client.optionsymbol(underlying=underlying, exchange=INDEX_EXCHANGE, expiry_date=expiry,
                                offset="ATM", option_type=opt)
    except Exception as exc:  # noqa: BLE001
        log(f"{underlying} optionsymbol raised {exc!r}")
        return None
    if not ok(r) or not r.get("symbol"):
        log(f"{underlying} optionsymbol {opt} failed: {r}")
        return None
    return {"symbol": r["symbol"], "lotsize": int(r.get("lotsize") or 0)}


def spread_pct(b: dict) -> float | None:
    """Bid-ask spread as % of mid, or None unless both sides are quoted and not crossed."""
    bid, ask = float(b.get("bid") or 0), float(b.get("ask") or 0)
    if bid <= 0 or ask < bid:
        return None
    return (ask - bid) / ((ask + bid) / 2) * 100


def illiquid_reason(b: dict, lotsize: int) -> str | None:
    """Why this book is not tradable for LOTS lots, or None if it passes every liquidity check."""
    sp = spread_pct(b)
    if sp is None:
        return "one side empty"
    if sp > MAX_SPREAD_PCT:
        return f"spread {sp:.1f}% > {MAX_SPREAD_PCT:g}%"
    if float(b.get("volume") or 0) < MIN_VOLUME_LOTS * lotsize:
        return f"volume {b.get('volume') or 0} < {MIN_VOLUME_LOTS * lotsize}"
    if min(float(b.get("bid_qty") or 0), float(b.get("ask_qty") or 0)) < LOTS * lotsize:
        return f"top of book {b.get('bid_qty')} x {b.get('ask_qty')} < {LOTS * lotsize}"
    return None


def liquid_option(client, underlying: str, opt: str, spot: float) -> tuple[dict | None, dict]:
    """(option, its book) for the liquid strike nearest the spot, or (None, {}) if no strike passes."""
    expiry = nearest_expiry(client, underlying, "options")
    if expiry is None:
        return None, {}
    try:
        r = client.optionchain(underlying=underlying, exchange=INDEX_EXCHANGE, expiry_date=expiry,
                               strike_count=STRIKE_RANGE)
    except Exception as exc:  # noqa: BLE001 - no chain means no option, never a crash
        log(f"{underlying} optionchain raised {exc!r}")
        return None, {}
    if not ok(r) or not r.get("chain"):
        log(f"{underlying} optionchain failed: {str(r)[:200]}")
        return None, {}
    legs = [(float(row["strike"]), row.get(opt.lower()) or {}) for row in r["chain"]]
    legs = sorted(((k, leg) for k, leg in legs if leg.get("symbol")), key=lambda x: abs(x[0] - spot))
    best = None
    for _strike, leg in legs:
        lot = int(leg.get("lotsize") or 0)
        sp = spread_pct(leg)
        if sp is not None and (best is None or sp < best[0]):
            best = (sp, leg["symbol"])
        # the chain screens on spread and volume; the live depth then has to pass every check
        if lot <= 0 or sp is None or sp > MAX_SPREAD_PCT or float(leg.get("volume") or 0) < MIN_VOLUME_LOTS * lot:
            continue
        ob = book(client, leg["symbol"])
        why = illiquid_reason(ob, lot)
        if why is None:
            return {"symbol": leg["symbol"], "lotsize": lot}, ob
        log(f"{underlying} {leg['symbol']} rejected: {why}")
    log(f"{underlying}: NO LIQUID {opt} among {len(legs)} strikes around {spot:.2f} (need spread <= "
        f"{MAX_SPREAD_PCT:g}%, volume >= {MIN_VOLUME_LOTS} lots, {LOTS} lot on both sides); tightest "
        + (f"{best[1]} at {best[0]:.1f}%" if best else "none: no strike is quoted on both sides"))
    return None, {}


def log_spreads(client, stamp: datetime) -> None:
    """Snapshot ATM CE / PE and front-future books of every index to stdout and the spreads CSV."""
    rows = []
    for und in INDICES:
        syms = []
        for opt in ("CE", "PE"):
            leg = atm_option(client, und, opt)
            if leg:
                syms.append(("ATM " + opt, leg["symbol"]))
        fx = nearest_expiry(client, und, "futures")
        if fx:
            syms.append(("FUT", f"{und}{fx}FUT"))
        spot = quote_ltp(client, und, INDEX_EXCHANGE)
        for kind, sym in syms:
            b = book(client, sym)
            log(f"SPREAD {und} {kind} {sym}: {spread_text(b)}")
            mid = (b["bid"] + b["ask"]) / 2 if b.get("bid") and b.get("ask") else None
            rows.append([stamp.isoformat(timespec="seconds"), und, kind, sym, spot, b.get("bid"), b.get("ask"),
                         b.get("ltp"), b.get("bid_qty"), b.get("ask_qty"), b.get("volume"),
                         round(b["ask"] - b["bid"], 2) if mid else None,
                         round((b["ask"] - b["bid"]) / mid * 100, 3) if mid else None])
            time.sleep(0.3)
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        new = not SPREAD_FILE.exists()
        with SPREAD_FILE.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "index", "kind", "symbol", "spot", "bid", "ask", "ltp", "bid_qty", "ask_qty",
                            "volume", "spread", "spread_pct_mid"])
            w.writerows(rows)
    except OSError as exc:
        log(f"spread CSV write failed: {exc!r}")


# =============================================================================
# STATE
# =============================================================================

def fresh_day(today: date) -> dict:
    return {"day": str(today), "books": {u: {"done": False, "atr": None, "position": None} for u in INDICES}}


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError) as exc:
            log(f"state unreadable ({exc!r}); starting fresh")
    return {"day": None, "books": {}, "closed": []}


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

def enter(client, state, und: str, side: int, atr: float, why: str) -> None:
    bk = state["books"][und]
    spot = quote_ltp(client, und, INDEX_EXCHANGE)
    if spot is None:
        log(f"{und} entry skipped: no index price")
        bk["done"] = True
        return
    kind = "CE" if side > 0 else "PE"
    if und in LIQUID_STRIKE_INDICES:
        opt, ob = liquid_option(client, und, kind, spot)
    else:
        opt = atm_option(client, und, kind)
        ob = book(client, opt["symbol"]) if opt else {}
    qty = LOTS * opt["lotsize"] if opt else 0
    fill = ob.get("ask") or ob.get("ltp")
    bk["position"] = {"side": side, "entry": spot, "stop": stop_price(spot, side, atr), "atr": atr,
                      "opened": datetime.now(IST).isoformat(timespec="seconds"),
                      "option": opt["symbol"] if opt else None, "qty": qty, "opt_fill": fill,
                      "opt_ltp": ob.get("ltp"), "opt_bid": ob.get("bid"), "opt_ask": ob.get("ask")}
    bk["done"] = True
    save_state(state)
    p = bk["position"]
    log(f"PAPER OPEN {und} {'LONG' if side > 0 else 'SHORT'} @ {spot:.2f} ({why}); stop {p['stop']:.2f} "
        f"({STOP_ATR * atr:.1f} pts); "
        + (f"buy {p['option']} x{qty} at the ask {fill} | {spread_text(ob)}" if opt
           else "NO OPTION BOUGHT, index points only") + "; exit 15:15")


def leave(client, state, und: str, why: str) -> bool:
    bk = state["books"][und]
    p = bk["position"]
    spot = quote_ltp(client, und, INDEX_EXCHANGE)
    if spot is None:
        log(f"{und} exit: no index price yet, retrying")
        return False
    ob = book(client, p["option"]) if p["option"] else {}
    fill = ob.get("bid") or ob.get("ltp")
    pts = p["side"] * (spot - p["entry"])
    net_pts = pts - COST_PCT / 100 * p["entry"]
    prem = (fill - p["opt_fill"]) * p["qty"] if (fill and p["opt_fill"]) else None
    prem_ltp = (ob["ltp"] - p["opt_ltp"]) * p["qty"] if (ob.get("ltp") and p.get("opt_ltp")) else None
    state["closed"].append({"day": state["day"], "index": und, "side": p["side"], "entry": p["entry"], "exit": spot,
                            "pts": pts, "net_pts": net_pts, "option": p["option"], "qty": p["qty"],
                            "opt_in_ask": p["opt_fill"], "opt_out_bid": fill, "premium_rs": prem,
                            "premium_rs_ltp": prem_ltp, "spread_in": (p["opt_ask"] or 0) - (p["opt_bid"] or 0),
                            "spread_out": (ob.get("ask") or 0) - (ob.get("bid") or 0), "why": why,
                            "opened": p["opened"], "closed": datetime.now(IST).isoformat(timespec="seconds")})
    bk["position"] = None
    save_state(state)
    log(f"PAPER CLOSE {und} {'LONG' if p['side'] > 0 else 'SHORT'} @ {spot:.2f} ({why}): {pts:+.1f} index pts "
        f"({net_pts:+.1f} after {COST_PCT:g}%); "
        + (f"sell {p['option']} at the bid {fill} | {spread_text(ob)}; " if p["option"] else "")
        + (f"option Rs {prem:+,.0f} at bid/ask" if prem is not None
           else "option P&L unknown" if p["option"] else "no option was bought")
        + (f", Rs {prem_ltp:+,.0f} at LTP" if prem_ltp is not None else "") + " (before charges)")
    return True


def summary(state) -> None:
    for und in INDICES:
        tot = [t for t in state["closed"] if t["index"] == und]
        if not tot:
            log(f"{und}: no trades yet")
            continue
        net = [t["net_pts"] for t in tot]
        w, lo = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
        prem = [t["premium_rs"] for t in tot if t.get("premium_rs") is not None]
        ltp = [t["premium_rs_ltp"] for t in tot if t.get("premium_rs_ltp") is not None]
        log(f"{und} trades so far {len(tot)}: win {sum(x > 0 for x in net) / len(tot) * 100:.0f}%, "
            f"PF {w / lo if lo else float('inf'):.2f}, {sum(net):+.0f} net index pts; option Rs {sum(prem):+,.0f} "
            f"at bid/ask, Rs {sum(ltp):+,.0f} at LTP over {len(prem)} trades (before charges)")


# =============================================================================
# MAIN LOOP
# =============================================================================

def check_signals(client, state, today: date) -> None:
    """At a candle close: look for each undone index's first signal in the window."""
    now = datetime.now(IST)
    for und in INDICES:
        bk = state["books"][und]
        if bk["done"]:
            continue
        frame = fetch_5m(client, und)
        if frame.empty:
            continue
        if bk["atr"] is None:
            bk["atr"] = atr_before(frame, today)
            if bk["atr"] is None:
                log(f"{und}: not enough history for the {ATR_DAYS}-day ATR; no trade today")
                bk["done"] = True
                continue
            log(f"{und} ATR{ATR_DAYS} {bk['atr']:.1f} pts; trigger {MOVE_ATR * bk['atr']:.1f} pts from the open, "
                f"stop {STOP_ATR * bk['atr']:.1f} pts")
        bars = session_bars(frame)
        bars = bars[(bars.index.date == today)
                    & (bars.index + timedelta(minutes=BAR_MINUTES) <= now - timedelta(seconds=BAR_DELAY))]
        sig = first_signal(bars, bk["atr"])
        if sig is not None:
            ts, side, close = sig
            sig_end = ts + timedelta(minutes=BAR_MINUTES)
            move = close - float(bars["open"].iloc[0])
            why = (f"{'up' if side > 0 else 'down'} {abs(move):.1f} pts = {abs(move) / bk['atr']:.2f} ATR "
                   f"by the {sig_end:%H:%M} close")
            if bars.index[-1] != ts:
                log(f"{und}: signal candle {sig_end:%H:%M} was missed (started late or a data gap); no trade ({why})")
                bk["done"] = True
            else:
                enter(client, state, und, side, bk["atr"], why)
        elif bars.index.size and (bars.index[-1] + timedelta(minutes=BAR_MINUTES)).time() >= WINDOW_END:
            log(f"{und}: no {MOVE_ATR:g} ATR move by {WINDOW_END:%H:%M}; no trade today "
                f"(open {float(bars['open'].iloc[0]):.2f}, last close {float(bars['close'].iloc[-1]):.2f})")
            bk["done"] = True
        time.sleep(HISTORY_PACE)
    save_state(state)


def watch_stops(client, state, today: date) -> None:
    sq = at(today, SQUARE_OFF)
    for und in INDICES:
        p = state["books"][und]["position"]
        if not p:
            continue
        if datetime.now(IST) >= sq:
            leave(client, state, und, "15:15 exit")
            continue
        spot = quote_ltp(client, und, INDEX_EXCHANGE)
        if spot is not None and ((p["side"] > 0 and spot <= p["stop"]) or (p["side"] < 0 and spot >= p["stop"])):
            leave(client, state, und, f"stop {p['stop']:.2f} ({und} {spot:.2f})")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    client = build_client()
    now = datetime.now(IST)
    today = now.date()
    log(f"{STRATEGY_TAG} starting, PAPER - no order is sent: {', '.join(INDICES)}; first 5m close "
        f"{WINDOW_START:%H:%M}-{WINDOW_END:%H:%M} at >= {MOVE_ATR:g} x ATR{ATR_DAYS} from the 09:15 open, go with "
        f"it, stop {STOP_ATR:g} ATR, exit {SQUARE_OFF:%H:%M}; {LOTS} lot ATM monthly option "
        f"({', '.join(LIQUID_STRIKE_INDICES)}: nearest strike with spread <= {MAX_SPREAD_PCT:g}%, else no option); "
        f"spreads every "
        f"{SPREAD_LOG_MINUTES} min to {SPREAD_FILE.name}")
    if now.weekday() >= 5:
        log("weekend; nothing to do")
        return 0
    state = load_state()
    if state.get("day") != str(today):
        for und, bk in (state.get("books") or {}).items():
            if bk.get("position"):
                log(f"{und} position from {state['day']} still in state (MIS squared off by the broker); dropping it")
        closed = state.get("closed", [])
        state = fresh_day(today)
        state["closed"] = closed
        save_state(state)
    next_spread = at(today, SPREAD_START)
    while next_spread < datetime.now(IST):
        next_spread += timedelta(minutes=SPREAD_LOG_MINUTES)
    next_bar = None
    try:
        while not _shutdown and datetime.now(IST) < at(today, END_OF_DAY):
            now = datetime.now(IST)
            if now >= next_spread and now.time() <= SPREAD_END:
                log_spreads(client, now)
                next_spread += timedelta(minutes=SPREAD_LOG_MINUTES)
            # candle-close signal checks inside the window (plus one bar for the last close)
            if at(today, WINDOW_START) <= now <= at(today, WINDOW_END) + timedelta(minutes=BAR_MINUTES):
                m = (now.hour * 60 + now.minute) // BAR_MINUTES * BAR_MINUTES
                bar_close = datetime.combine(today, dtime(m // 60, m % 60), tzinfo=IST) + timedelta(seconds=BAR_DELAY)
                if now >= bar_close and next_bar != bar_close:
                    next_bar = bar_close
                    if not all(state["books"][u]["done"] for u in INDICES):
                        check_signals(client, state, today)
            watch_stops(client, state, today)
            if (now.time() > SQUARE_OFF and now.time() > SPREAD_END
                    and not any(state["books"][u]["position"] for u in INDICES)):
                break
            time.sleep(STOP_POLL_SECONDS)
        summary(state)
    finally:
        save_state(state)
    log("done for the day")
    return 0


if __name__ == "__main__":
    sys.exit(main())

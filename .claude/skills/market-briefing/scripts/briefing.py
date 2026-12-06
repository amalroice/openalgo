"""Market briefing data: index state, VIX range, breadth, CPR levels and the host strategies' gates.

Pure read-only: quotes and history from the local OpenAlgo server, constants and pure helpers from the
host scripts in strategies/scripts/ (so every gate shown is the live one), today's strategy logs and
state files. It never places, modifies or cancels an order and never edits a strategy.

Run (repo root): uv run python .claude/skills/market-briefing/scripts/briefing.py  (prints JSON)
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from openalgo import api

ROOT = Path(__file__).resolve().parents[4]
IST = ZoneInfo("Asia/Kolkata")
SCRIPTS = ROOT / "strategies" / "scripts"
INDICES = [("NIFTY", "NSE_INDEX"), ("BANKNIFTY", "NSE_INDEX"), ("SENSEX", "BSE_INDEX"),
           ("NIFTYNXT50", "NSE_INDEX"), ("MIDCPNIFTY", "NSE_INDEX"), ("INDIAVIX", "NSE_INDEX")]
OPEN_T, CLOSE_T = time(9, 15), time(15, 30)


# ----------------------------------------------------------------------------- helpers
def script(prefix: str) -> Path | None:
    hits = sorted(p for p in SCRIPTS.glob(prefix + "*.py"))
    return hits[0] if hits else None


def constants(path: Path) -> dict:
    """Module-level UPPER_CASE literal constants of a host script (no code is executed)."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.isupper():
                try:
                    out[name] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    out[name] = ast.unparse(node.value)
    return out


def hhmm(v) -> str:
    """'dtime(10, 15)' (unparsed constant) -> '10:15'."""
    m = re.match(r"\w*time\((\d+),\s*(\d+)", str(v))
    return f"{int(m.group(1)):02d}:{int(m.group(2)):02d}" if m else str(v)


def strset(v) -> list[str]:
    """frozenset({...}) unparsed constant or a real set -> sorted list of its strings."""
    return sorted(v) if isinstance(v, (set, frozenset, list, tuple)) else sorted(re.findall(r"['\"]([^'\"]+)['\"]", str(v)))


def load_module(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def history(c, sym, exch, interval, start, end) -> pd.DataFrame:
    r = c.history(symbol=sym, exchange=exch, interval=interval, start_date=str(start), end_date=str(end))
    if not isinstance(r, pd.DataFrame) or r.empty:
        return pd.DataFrame()
    r.index = pd.to_datetime(r.index)
    if r.index.tz is not None:
        r.index = r.index.tz_convert(IST).tz_localize(None)
    return r[~r.index.duplicated(keep="last")].sort_index()


def r2(x, n=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


# ----------------------------------------------------------------------------- sections
def session_info(c, now: datetime) -> dict:
    today = now.date()
    hol = {}
    try:
        for h in (c.holidays(year=today.year) or {}).get("data", []):
            if "NSE" in h.get("closed_exchanges", []):
                hol[h["date"]] = h.get("description", "")
    except Exception:  # noqa: BLE001 - holiday list is informational
        pass
    trading_today = today.weekday() < 5 and str(today) not in hol
    t = now.time()
    phase = ("closed (holiday: " + hol[str(today)] + ")" if str(today) in hol else
             "closed (weekend)" if today.weekday() >= 5 else
             "pre-open" if t < OPEN_T else "open" if t < CLOSE_T else "after close")
    nxt = today + timedelta(days=1)
    while nxt.weekday() >= 5 or str(nxt) in hol:
        nxt += timedelta(days=1)
    upcoming = [f"{d} {n}" for d, n in sorted(hol.items()) if today < date.fromisoformat(d) <= today + timedelta(14)]
    return {"now": now.strftime("%Y-%m-%d %H:%M IST %a"), "phase": phase, "trading_today": trading_today,
            "next_session": str(nxt) + " " + nxt.strftime("%a"), "holidays_next_14d": upcoming}


def index_state(c, sym, exch, quote, now: datetime, live_session: bool) -> dict:
    d = history(c, sym, exch, "D", now.date() - timedelta(days=130), now.date())
    if d.empty:
        return {"symbol": sym, "error": "no daily history"}
    if live_session and d.index[-1].date() == now.date():
        prior = d.iloc[:-1]
    else:
        prior = d if not live_session else d[d.index.date < now.date()]
    last = prior.iloc[-1]
    rng = prior.high - prior.low
    atr14 = rng.iloc[-14:].mean()
    atr60 = rng.iloc[-60:].mean()
    p = (last.high + last.low + last.close) / 3
    bc, tc = (last.high + last.low) / 2, 2 * p - (last.high + last.low) / 2
    width = abs(tc - bc) / p * 100
    hist_w = [abs((2 * ((h + lo + cl) / 3) - (h + lo) / 2) - (h + lo) / 2) / ((h + lo + cl) / 3) * 100
              for h, lo, cl in zip(prior.high.iloc[-61:-1], prior.low.iloc[-61:-1], prior.close.iloc[-61:-1],
                                   strict=False)]
    pct = sum(w <= width for w in hist_w) / len(hist_w) * 100 if hist_w else None
    q = quote or {}
    out = {"symbol": sym, "prev_session": str(prior.index[-1].date()), "prev_close": r2(last.close),
           "prev_high": r2(last.high), "prev_low": r2(last.low), "prev_range": r2(last.high - last.low),
           "atr14_daily_range": r2(atr14), "atr14_over_atr60": r2(atr14 / atr60, 2),
           "high_20d": r2(prior.high.iloc[-20:].max()), "low_20d": r2(prior.low.iloc[-20:].min()),
           "sma20_daily": r2(prior.close.iloc[-20:].mean()),
           "close_vs_sma20": "above" if last.close > prior.close.iloc[-20:].mean() else "below",
           "cpr": {"P": r2(p), "TC": r2(max(tc, bc)), "BC": r2(min(tc, bc)), "R1": r2(2 * p - last.low),
                   "S1": r2(2 * p - last.high), "R2": r2(p + (last.high - last.low)),
                   "S2": r2(p - (last.high - last.low)), "width_pct": r2(width, 3),
                   "width_percentile_60d": r2(pct, 0)},
           "ltp": r2(q.get("ltp")), "open": r2(q.get("open")), "day_high": r2(q.get("high")),
           "day_low": r2(q.get("low"))}
    if live_session and q.get("open"):
        o, ltp = q["open"], q["ltp"]
        out["gap_pct"] = r2((o - last.close) / last.close * 100)
        out["chg_pct"] = r2((ltp - last.close) / last.close * 100)
        out["from_open_atr"] = r2((ltp - o) / atr14, 2)
        out["up_from_day_low_pct"] = r2((ltp - q["low"]) / q["low"] * 100)
        out["down_from_day_high_pct"] = r2((q["high"] - ltp) / q["high"] * 100)
        bars = history(c, sym, exch, "5m", now.date(), now.date())
        if len(bars) >= 2:
            out["sma45_5m"] = r2(pd.concat([history(c, sym, exch, "5m", now.date() - timedelta(days=7),
                                                    now.date() - timedelta(days=1)).close,
                                            bars.close]).iloc[-45:].mean())
            out["first_5m_range"] = r2(bars.high.iloc[0] - bars.low.iloc[0])
    return out


def breadth(c, symbols: list[str]) -> dict:
    r = c.multiquotes(symbols=[{"symbol": s, "exchange": "NSE"} for s in symbols])
    adv = dec = rd = 0
    movers = []
    for x in (r or {}).get("results", []):
        d = x.get("data") or {}
        ltp, pc = d.get("ltp"), d.get("prev_close")
        if not ltp or not pc:
            continue
        rd += 1
        adv += ltp > pc
        dec += ltp < pc
        movers.append((x["symbol"], (ltp - pc) / pc * 100))
    movers.sort(key=lambda m: m[1])
    hi, lo = max(adv, dec), max(1, min(adv, dec))
    return {"readable": rd, "advancers": adv, "decliners": dec, "ratio": r2(hi / lo, 2),
            "side": "up" if adv > dec else "down" if dec > adv else "flat",
            "top_gainers": [(s, r2(p)) for s, p in movers[-3:][::-1]],
            "top_losers": [(s, r2(p)) for s, p in movers[:3]]}


def strategies(now: datetime, vix: float | None, idx: dict, br: dict, live_session: bool) -> list[dict]:
    cfg = json.loads((ROOT / "strategies" / "strategy_configs.json").read_text(encoding="utf-8"))
    out = []
    for key, v in cfg.items():
        if not v.get("is_scheduled"):
            continue
        path = ROOT / v["file_path"].replace("\\", "/")
        if not path.is_file():
            continue
        k = constants(path)
        mode = ("LIVE" if (k.get("TRADE_LIVE") is True or k.get("DRY_RUN") is False) else "paper")
        gates = []
        name = key.split("_20")[0]
        if "VIX_MIN" in k or "QUALITY_VIX_MIN" in k:
            lo = k.get("VIX_MIN", k.get("QUALITY_VIX_MIN"))
            tag = "" if "VIX_MIN" in k else "QUALITY book "
            hi = k.get("VIX_MAX")
            hi = None if hi in (None, "float('inf')") else hi
            ok = vix is not None and vix >= lo and (hi is None or vix <= hi)
            gates.append(f"{tag}VIX {lo}{'-' + str(hi) if hi else '+'}: {'open' if ok else 'CLOSED'} (VIX {vix})")
        if k.get("BREADTH_MIN") and br:
            ok = br["ratio"] is not None and br["ratio"] >= k["BREADTH_MIN"]
            gates.append(f"NIFTY 50 breadth >= {k['BREADTH_MIN']}x one-sided: {'met' if ok else 'not met'} "
                         f"({br['advancers']} up / {br['decliners']} down)")
        if k.get("NO_NEW_ENTRY_BEFORE") or k.get("WINDOW_START"):
            a = k.get("NO_NEW_ENTRY_BEFORE", k.get("WINDOW_START"))
            b = k.get("NO_NEW_ENTRY_AFTER", k.get("WINDOW_END"))
            gates.append(f"entry window {hhmm(a)} - {hhmm(b)}")
        if k.get("MOVE_ATR"):
            und = "NIFTY" if "nifty_trend" in key else "NIFTYNXT50 / MIDCPNIFTY"
            gates.append(f"trigger: close >= {k['MOVE_ATR']} x ATR{k.get('ATR_DAYS', 14)} from the 09:15 open "
                         f"({und})")
        if k.get("MAX_PRIOR_MOVE_PCT"):
            gates.append(f"skip if already moved >= {k['MAX_PRIOR_MOVE_PCT']}% its way from day high/low")
        if k.get("SKIP_PREV_RANGE_E"):
            n = idx.get("NIFTY", {})
            if vix and n.get("prev_range") and (n.get("open") or n.get("ltp")):
                o = n.get("open") or n.get("ltp")
                e = o * vix / 100 / math.sqrt(252)
                why = []
                if n["prev_range"] > k["SKIP_PREV_RANGE_E"] * e:
                    why.append(f"yesterday's range {n['prev_range']:.0f} > {k['SKIP_PREV_RANGE_E']} E")
                if live_session and n.get("first_5m_range") and n["first_5m_range"] > k["SKIP_FIRST_BAR_E"] * e:
                    why.append(f"09:15 candle {n['first_5m_range']:.0f} > {k['SKIP_FIRST_BAR_E']} E")
                gates.append(f"day filter: {'SKIP - ' + '; '.join(why) if why else 'trade'} (E {e:.0f} pts)")
        if "banknifty_cpr" in key:
            b = idx.get("BANKNIFTY", {})
            if b.get("cpr") and b.get("open") and live_session:
                try:
                    m = load_module(path, "bnf_cpr_brief")
                    lv = m.cpr_levels(b["prev_high"], b["prev_low"], b["prev_close"])
                    z = m.zone_of(b["open"], lv)
                    gates.append(f"open zone {z}: {'NO TRADING (skip zone)' if z in m.SKIP_ZONES else 'tradable'}")
                except Exception as exc:  # noqa: BLE001
                    gates.append(f"zone check unavailable ({exc.__class__.__name__})")
            if k.get("SKIP_ZONES"):
                gates.append(f"no trading on days opening in zones {', '.join(strset(k['SKIP_ZONES']))}")
        logs = sorted((ROOT / "log" / "strategies").glob(f"{key}_{now:%Y%m%d}_*.log")) or             sorted((ROOT / "log" / "strategies").glob(f"{key}_20[0-9][0-9][01][0-9][0-3][0-9]_*.log"))
        tail = []
        if logs:
            lines = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
            tail = [ln for ln in lines if any(w in ln.lower() for w in ("entry", "exit", "stop", "signal",
                                                                       "filled", "square", "skip", "paper"))][-4:]
        out.append({"key": key, "name": v.get("name"), "mode": mode, "running": v.get("is_running"),
                    "schedule": f"{v.get('schedule_start')}-{v.get('schedule_stop')}", "gates": gates,
                    "log_latest": logs[-1].name if logs else None, "log_tail": tail, "file": name})
    return out


# ----------------------------------------------------------------------------- main
def main() -> int:
    load_dotenv(ROOT / ".env")
    c = api(api_key=os.environ["OPENALGO_API_KEY"], host=os.environ.get("HOST_SERVER", "http://127.0.0.1:5000"))
    now = datetime.now(IST).replace(tzinfo=None)
    sess = session_info(c, now)
    live_session = sess["trading_today"] and sess["phase"] in ("open", "after close")
    qs = {x["symbol"]: x.get("data") for x in
          (c.multiquotes(symbols=[{"symbol": s, "exchange": e} for s, e in INDICES]) or {}).get("results", [])}
    idx = {s: index_state(c, s, e, qs.get(s), now, live_session) for s, e in INDICES if s != "INDIAVIX"}
    vq = qs.get("INDIAVIX") or {}
    vix = r2(vq.get("ltp"))
    n = idx["NIFTY"]
    ref = n.get("open") if live_session and n.get("open") else n.get("ltp") or n.get("prev_close")
    e = ref * vix / 100 / math.sqrt(252) if vix and ref else None
    vix_block = {"vix": vix, "vix_prev_close": r2(vq.get("prev_close")), "vix_day_high": r2(vq.get("high")),
                 "vix_day_low": r2(vq.get("low")),
                 "nifty_expected_1sd_range_pts": r2(e, 0),
                 "nifty_band_1E": [r2(ref - e, 0), r2(ref + e, 0)] if e else None,
                 "nifty_band_2E": [r2(ref - 2 * e, 0), r2(ref + 2 * e, 0)] if e else None,
                 "band_centre": "today's open" if live_session else "last price (next session's open moves it)"}
    sx = script("sensex_cluster_breakout_")
    br = breadth(c, constants(sx)["BREADTH_CONSTITUENTS"]) if sx else {}
    out = {"session": sess, "vix": vix_block, "indices": idx, "nifty50_breadth": br,
           "strategies": strategies(now, vix, idx, br, live_session),
           "note": "Information for decisions, not a forecast. No orders are placed by this script."}
    if "--json" in sys.argv:
        sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")
        return 0
    sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

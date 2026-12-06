---
name: market-briefing
description: Produce a market briefing for the user's Indian index trading - pre-market, intraday or end-of-day. Use when the user asks for a market briefing, pre-market notes, "what is the market doing", "how does today look", news for today, levels for NIFTY / BANKNIFTY / SENSEX / NIFTY NEXT 50 / MIDCAP NIFTY, the VIX range, or which host strategies can trade today. Gathers live index state, India VIX expected range, NIFTY 50 breadth, CPR levels, each host strategy's live gates and latest log, plus dated news and the event calendar. It informs decisions; it does not forecast candles or pick entries.
---

# Market briefing

A short, factual briefing that puts the market's current state next to the user's own strategy
rules. **It is information, not a forecast.** Years of tests in this repo (chart patterns, SMC/ICT,
divergences, inside candles, CPR fades on new indices) found no reliable way to predict the next few
candles, so the briefing never claims to. It never places, modifies or cancels an order and never
edits a strategy.

## Step 1 - gather the data

From the repo root (the local OpenAlgo server must be running on port 5000):

```
uv run python .claude/skills/market-briefing/scripts/briefing.py
```

It prints one JSON object:

- `session`: time, phase (pre-open / open / after close / closed), next session, NSE holidays in the next 14 days.
- `vix`: India VIX now, and NIFTY's VIX-implied 1-sigma day range E = price x VIX / 100 / sqrt(252), with the +/-1E and +/-2E bands. In the repo's 2016-2026 study NIFTY's day high-low averaged about 1E and stayed within 2E on about 95% of days. Before the open the band is centred on the last price; the real centre is the 09:15 open.
- `indices`: per index the previous session's OHLC, ATR14 (mean daily range), ATR14/ATR60, 20-day high/low, close vs daily SMA20, the CPR ladder (P, TC, BC, R1, S1, R2, S2) with CPR width and its percentile over the last 60 days. During the session it adds gap %, change %, the move from the open in ATR units, the distance from the day high and low in %, the 5m SMA45 and the first 5m candle's range.
- `nifty50_breadth`: advancers / decliners of the NIFTY 50, the one-sided ratio, and the top three gainers and losers.
- `strategies`: every scheduled host strategy, LIVE or paper, with its gates evaluated now (VIX band, breadth, entry window, ATR trigger, 0.6% already-moved rule, BANKNIFTY CPR open zone, straddle day filter) and the last few log lines of its latest log.

Weekend / holiday: the quote fields hold the last session's values. Say so, and treat the levels as the setup for the next session.

## Step 2 - news and events (WebSearch, standard mode, all searches in one turn)

Search only for what moves Indian index intraday trading, and keep only items dated today or since the
previous session's close. Drop anything older and say when nothing fresh was found.

- `Indian stock market news today NIFTY SENSEX` plus the date
- `GIFT Nifty today` (pre-open indication)
- `US stock market close Dow Nasdaq` (overnight cue)
- `FII DII data` for the previous session
- `RBI policy`, `India CPI` / `GDP` / `IIP` release dates and `Fed meeting` if one falls this week
- Results or big news for heavy NIFTY / BANKNIFTY weights (HDFCBANK, ICICIBANK, RELIANCE, INFY, TCS, SBIN, AXISBANK, KOTAKBANK) only if the search shows something today

Cite each item with its source and time. Never invent a headline, a number or a GIFT Nifty level. If
a search returns nothing dated, write "no fresh item found".

## Step 3 - write the briefing

Plain text, no icons or emojis (repo rule). Keep it to one screen. Sections in this order:

1. **Session**: date, phase, next session, holidays. Expiry today? NIFTY weekly expiry is Tuesday, SENSEX weekly Thursday, BANKNIFTY / NXT50 / MIDCP monthly on the last Tuesday of the month (check `client.expiry()` if unsure; exchanges move these).
2. **Overnight and news**: 3-6 dated bullets from step 2 with sources.
3. **Volatility**: VIX and its change, the NIFTY E range and the 1E / 2E bands. Say whether ATR14/ATR60 is expanding (> 1.1) or contracting (< 0.9).
4. **Levels**: one compact table for NIFTY, BANKNIFTY and SENSEX: previous high/low/close, P, TC/BC, R1/S1, R2/S2, 20-day high/low, CPR width percentile (narrow <= 40, wide >= 70).
5. **Breadth and intraday state** (in session only): advancers / decliners, ratio, side; move from open in ATR; distance from the day high/low.
6. **Your strategies today**: one line each - name, LIVE/paper, which gates are open or closed now, and what the latest log shows (position, skip, exit). Point out gates that are near their threshold (VIX within 0.5 of a band edge, breadth near 2x, move from open near the 0.7 / 0.5 ATR trigger, BANKNIFTY opening in a skip zone, straddle day filter).
7. **Risk notes**: event risk from step 2, expiry, gap size vs ATR, holidays.

Close with one line: "Information only - entries come from the strategies' own rules."

## What not to do

- Do not predict direction or the next candles, and do not label anything a "perfect entry". If the user asks for a call, give the facts that bear on it (levels, the trend vs SMA20, breadth, what the strategy rules would need) and say plainly that no tested method predicts the next few candles.
- Do not suggest changing a strategy's rules from a single day's briefing. Rule changes go through backtests (backtesting/) and the user's decision.
- Do not place orders, toggle analyzer mode or start / stop host strategies from this skill.
- Do not share the user's name, email or account details in web searches.

## When the script fails

- Connection refused: the OpenAlgo server is not running; ask the user to start it (`uv run app.py`).
- Empty history or quotes: the broker session may have expired (tokens roll at about 03:00 IST); ask the user to log in again. Empty Angel history often means rate limiting; wait and rerun once.
- A host script renamed or removed: the strategies list simply omits it; mention it.

# MCX commodity strategies (run by hand each day)

Three strategies built on 2026-12-05. All are PAPER (`TRADE_LIVE = False`): they log every
entry and exit with the contract price and send no order. They are not in the `/python`
host; start each one yourself from a terminal in the project folder (`C:\OpenAlgo\openalgo`)
while OpenAlgo is running and the broker is logged in.

| Script | What it trades | Start | It stops by itself |
| --- | --- | --- | --- |
| `gold_swing_donchian.py` | GOLDM, 1-hour 55-candle breakout, 4 ATR trailing stop, held overnight (NRML) | before 09:00 | at the session close (23:30 / 23:55) |
| `natgas_pullback_4h.py` | NATGASMINI, 4-hour SMA20 trend + RSI(2) pullback, held overnight (NRML) | before 09:00 | at the session close (23:30 / 23:55) |
| `natgas_us_open_momentum.py` | NATGASMINI, follow a 0.8 ATR move at the US open, intraday (MIS) | before 19:00 | 2 hours after the US open (21:00 / 22:00) |

Run each in its own terminal window:

```
uv run python strategies/commodities/gold_swing_donchian.py
uv run python strategies/commodities/natgas_pullback_4h.py
uv run python strategies/commodities/natgas_us_open_momentum.py
```

To keep a log file as well as the screen output (PowerShell):

```
uv run python strategies/commodities/natgas_us_open_momentum.py | Tee-Object -Append log\natgas_us_open.log
```

Notes

- Weekdays only; on a weekend each script says so and exits.
- Stop a script with Ctrl+C. It saves its state first.
- State files are in `strategies/state/` (`gold_swing_donchian.json`, `natgas_pullback_4h.json`,
  `natgas_us_open_momentum.json`). The two swing strategies carry their open position and any
  pending next-open order in this file from one day to the next, so start them every
  trading day. If you miss a day, the next start catches up on the candles it missed.
- The US-open strategy skips the day if it is started more than 5 minutes after the US open
  (19:00 IST in US summer, 20:00 in winter).
- Contract rolls are automatic: gold 10 days before expiry, natural gas 3 days before.
- Before switching any of them to `TRADE_LIVE = True`, place one manual order to confirm the
  quantity the broker expects (lot size 250 for NATGASMINI; check GOLDM).

Backtests 2016-2026, after costs, in percent of price

| Strategy | Trades/week | Win % | PF |
| --- | --- | --- | --- |
| Gold swing | 0.75 | 48 | 1.90 |
| Natgas 4h pullback | 0.32 | 70 | 2.08 |
| Natgas US open | 0.49 | 63 | 1.89 |
| All three | 1.56 | 57 | 1.95 |

Replay checks (each script against its backtest):
`backtesting/gold_swing/check_live_logic.py`, `backtesting/gold_swing/check_natgas_logic.py`,
`backtesting/mcx_intraday/check_us_open_logic.py`.

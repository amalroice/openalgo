"""Research-paper PDF of the seven-strategy study (reads out/results.json, out/*.csv, out/*.pkl, out/fig_*.png).

Run: uv run --with reportlab python backtesting/seven_strats/report.py
Output: out/Seven_Strategies_Robustness_Study_2026-12-06.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
MAN = json.loads((OUT / "freeze_manifest.json").read_text(encoding="utf-8"))
PDF = OUT / "Seven_Strategies_Robustness_Study_2026-12-06.pdf"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10, leading=13.2,
                      alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10, alignment=0)
CAP = ParagraphStyle("cap", parent=BODY, fontName="Times-Italic", fontSize=8.5, leading=10.5, alignment=0,
                     spaceBefore=2, spaceAfter=10)
H1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Times-Bold", fontSize=13, spaceBefore=12, spaceAfter=5)
H2 = ParagraphStyle("h2", parent=ss["Heading3"], fontName="Times-Bold", fontSize=11, spaceBefore=8, spaceAfter=3)
TITLE = ParagraphStyle("title", parent=ss["Title"], fontName="Times-Bold", fontSize=18, leading=22)
CENTER = ParagraphStyle("center", parent=BODY, alignment=1)
CELL = ParagraphStyle("cell", parent=BODY, fontName="Helvetica", fontSize=7.4, leading=9, alignment=0,
                      spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")


def rs(x, lakh=False) -> str:
    if x is None:
        return "-"
    if lakh:
        return f"{x / 1e5:+.2f}L"
    return f"{x:+,.0f}"


def P(t, st=BODY):
    return Paragraph(t, st)


def table(rows, widths, head=1, zebra=True, fs=7.4, bold_last=False):
    data = [[Paragraph(str(c), CELLB if i < head else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=head)
    st = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8bcc6")),
          ("BACKGROUND", (0, 0), (-1, head - 1), colors.HexColor("#e6e9f0")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(head, len(rows)):
            if (i - head) % 2:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f7fa")))
    if bold_last:
        st.append(("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#e6e9f0")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, w=16.5, caption=None):
    from PIL import Image as PI
    p = OUT / name
    iw, ih = PI.open(p).size
    out = [Image(str(p), width=w * cm, height=w * cm * ih / iw)]
    if caption:
        out.append(P(caption, CAP))
    return KeepTogether(out)


def scenario_figure():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    fig_, ax = plt.subplots(figsize=(8, 3.8))
    lab = {"A": ("A. All seven, index points", "#1f2a44", "-"),
           "C": ("C. All seven, afternoon at 3% spread", "#c9405a", "-"),
           "D": ("D. Five (no afternoon, no BNF 1m)", "#2e9e5b", "-"),
           "E": ("E. Four index-option strategies", "#e0712c", "--")}
    for k, (name, col, ls) in lab.items():
        c = pd.read_pickle(OUT / f"curve_{k}.pkl") / 1e5
        ax.plot(c.index, c, color=col, ls=ls, lw=1.3, label=name)
    ax.set_ylabel("Rs lakh (1 lot each)")
    ax.set_title("Combined equity under the sensitivity scenarios, 2020-10 .. 2026-12", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig_.tight_layout()
    fig_.savefig(OUT / "fig_scenarios.png", dpi=200)
    plt.close(fig_)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.drawString(2 * cm, 1.2 * cm, "Seven-strategy robustness study - OpenAlgo host strategies - 2026-12-06")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> int:
    scenario_figure()
    S = R["strategies"]
    C = R["combined"]
    MP = R["mc_portfolio"]
    CO = R["correlation"]
    CAPI = R["capital"]
    T = R["together"]
    SC = R["scenarios"]
    t = pd.read_pickle(OUT / "trades_is.pkl")
    cap_d = A.capital(t[~t.strategy.isin(["Afternoon momentum", "BANKNIFTY 1m cluster"])])
    oos = pd.read_pickle(OUT / "trades_oos.pkl")
    b1 = oos[oos.strategy == "BANKNIFTY 1m cluster"].sort_values("t_in").iloc[-200:]
    gross_pf = A.pf(b1.pts + 10)
    story = []

    # ------------------------------------------------------------------ title + abstract
    story += [Spacer(1, 1.2 * cm),
              P("Out-of-Sample, Monte Carlo and Portfolio Analysis of Seven Frozen Intraday Index Strategies",
                TITLE),
              P("OpenAlgo host strategies (NIFTY, SENSEX, BANKNIFTY, NIFTY NEXT 50, MIDCAP NIFTY)", CENTER),
              P("Study date: 6 December 2026. Data to 4 December 2026.", CENTER), Spacer(1, 0.6 * cm)]
    abstract = (
        "<b>Abstract.</b> We freeze the seven strategies registered on the OpenAlgo /python host, record a "
        "SHA-256 manifest of each script and its rule constants, and evaluate them without changing any entry, "
        "stop, target or indicator. Three questions are asked: does each strategy hold up on data that played "
        "no part in its design; what drawdowns and losing streaks are plausible under randomised trade "
        "sequences; and do the seven diversify one another. Clean, never-seen history exists for only three of "
        "the seven. On it, the NIFTY trend-day strategy holds (2015: 73 trades, PF 1.76) and the VIX straddle "
        f"holds in its model (2016-10..2024-11: 1,531 days, PF 1.30), while the BANKNIFTY 1m cluster fails "
        f"(last 200 trades before 2020-10: win 30%, PF 0.60; PF {gross_pf:.2f} even before costs). "
        "The other four were tuned on their whole history and cannot be validated out of sample. Combined "
        f"(1 lot each, index points, 2020-10..2026-12, all seven active) the book shows trade PF {C['trade_PF']}, "
        f"maximum drawdown Rs {abs(C['max_dd_rs']) / 1e5:.2f} lakh and {C['months_positive%']}% profitable "
        f"months; a day-block bootstrap puts the 99th-percentile drawdown at Rs {abs(MP['boot_dd_p99']) / 1e5:.2f} "
        f"lakh. Daily P&amp;L correlation averages {CO['avg_daily_corr']:.2f}: the strategies diversify well, "
        "except that the trend-following ones (NIFTY 2-candle, trend-day, SENSEX cluster, afternoon momentum) "
        "take the same direction on 70-90% of shared days. Afternoon momentum dominates the index-point "
        "result but turns negative at the 3% option spreads actually quoted, which cuts the combined profit "
        "by 61%.")
    story += [P(abstract), Spacer(1, 0.3 * cm)]

    # ------------------------------------------------------------------ 1. freeze
    story.append(P("1. The seven strategies and the freeze", H1))
    story.append(P(
        "All seven scripts were hashed on 6 December 2026 (backtesting/seven_strats/freeze.py, manifest "
        "out/freeze_manifest.json). Every test in this paper first re-checks the manifest and refuses to run if "
        "any host script or any of its upper-case rule constants has changed. No strategy file was edited "
        "for this study. The SENSEX host script differs from its tracked example only by a one-day loss cap "
        "dated 2026-11-25, which does nothing on any other date."))
    status = {"NIFTY 2-candle": "LIVE", "SENSEX cluster": "LIVE", "BANKNIFTY CPR": "LIVE",
              "BANKNIFTY 1m cluster": "paper", "NIFTY trend-day": "paper", "Afternoon momentum": "paper",
              "VIX straddle": "paper"}
    what = {"NIFTY 2-candle": "Two same-colour 5m candles clear of VWAP and SMA45, 100-pt ITM weekly option",
            "SENSEX cluster": "Breakout of >= 4 candles in a 0.25% box; VIX, NIFTY breadth, 0.6% rule; 0.4% trail",
            "BANKNIFTY CPR": "R1/S1 rejection fade on narrow-CPR days, VWAP side, VIX 12-25; 200-pt ITM monthly",
            "BANKNIFTY 1m cluster": "1m box breakout, VIX > 13, 0.6% rule, R-based lock / tighten / time stop",
            "NIFTY trend-day": "First 5m close 0.7 ATR from the open (10:45-14:00), stop 0.4 ATR, exit 15:15",
            "Afternoon momentum": "Same idea 12:00-15:00 on NXT50 and MIDCP, 0.5 ATR / stop 0.3 ATR, ATM monthly",
            "VIX straddle": "Short ATM weekly straddle 09:20; exit outside open +/- 1 E or premium +25%; day filter"}
    rows = [["Strategy", "Status", "Rules (summary)", "Rules last changed", "Host SHA-256"]]
    for s in A.ORDER:
        rows.append([s, status[s], what[s], S[s]["freeze"], MAN["strategies"][s]["host_sha256"][:16]])
    story += [table(rows, [3.0 * cm, 1.2 * cm, 7.2 * cm, 2.2 * cm, 3.0 * cm]),
              P("Table 1. The frozen strategies. Short names used below: NF2C, SXCL, BNCPR, BN1M, NFTD, AFTM, "
                "STRD.", CAP)]

    # ------------------------------------------------------------------ 2. data + method
    story.append(P("2. Data and method", H1))
    story.append(P(
        "<b>Engines.</b> Each strategy is replayed by the harness that was checked trade-for-trade against its "
        "own script earlier (engines.nifty, engines.bnf, compare.run_sensex, metals_strats.bnf1m, "
        "compare.run_trend, monthwise.trades, straddle_bt.run). The engines import the host scripts' constants "
        "and functions, so they trade the frozen rules. BANKNIFTY 1m stops that the next bar opens through are "
        "filled at that open (the honest fill), not at the stop level."))
    story.append(P(
        "<b>Valuation.</b> One lot each, as traded live. P&amp;L is index points x lot size after a fixed point "
        "cost (NIFTY 3, BANKNIFTY CPR 5, SENSEX 10, BANKNIFTY 1m 10, afternoon momentum 0.02% of price). The "
        "straddle is valued with Black-Scholes premiums at IV = India VIX on a trading-time clock, with "
        "brokerage, STT and 1 point a leg of slippage; there is no real option history behind it. Index-point "
        "valuation ignores option premium slippage and theta; an earlier study found 0.5% premium slippage "
        "lowers the 10-year combined PF from 1.46 to 1.28. Section 9 tests the biggest exposure to that, "
        "afternoon momentum's option spreads."))
    story.append(P(
        "<b>Windows.</b> Each strategy's own history runs from 2015/2016 to 4 Dec 2026 (BANKNIFTY 1m from "
        "2020-10). The combined book is measured on 2020-10-01..2026-12-04 (1,612 business days, 75 months), "
        "the window in which all seven have data. MIDCPNIFTY data starts 2022-01, so before then afternoon "
        "momentum trades NIFTY NEXT 50 only."))
    story.append(P(
        "<b>Unseen data.</b> The broker serves NIFTY and BANKNIFTY index 5m bars from 2015-01 and BANKNIFTY 1m "
        "bars from 2017, but not India VIX, SENSEX, stocks or NIFTY NEXT 50 before 2016. Two blocks were "
        "fetched for this study: NIFTY 5m 2015 (18,388 bars, 246 days) and BANKNIFTY 1m 2017-01..2020-09 "
        "(346,747 bars, 928 days, matching the existing 5m file to the point). Strategies that need VIX, "
        "breadth or stock VWAP cannot run on the 2015 block."))

    # ------------------------------------------------------------------ 3. OOS
    story.append(P("3. Out-of-sample testing", H1))
    story.append(P(
        "A test window counts as out-of-sample only if no rule, filter or parameter was chosen while looking "
        "at it. Table 2 grades each strategy's available evidence honestly. 'Research split' is the hold-out "
        "used when the strategy was first designed; for four strategies rules were later added on the full "
        "history, so that split is contaminated and is shown for reference only."))
    rows = [["Strategy", "Unseen window", "Trades", "Win %", "PF", "Net Rs", "Backtest PF", "Verdict"]]
    verdict = {"NIFTY 2-candle": "Cannot be tested: no unseen history",
               "SENSEX cluster": "Cannot be tested: no unseen history",
               "BANKNIFTY CPR": "Cannot be tested: no unseen history",
               "BANKNIFTY 1m cluster": "FAILS",
               "NIFTY trend-day": "PASSES",
               "Afternoon momentum": "Semi-clean only; fails on spreads (Sec. 9)",
               "VIX straddle": "PASSES in the model; weak 2016-18"}
    for s in A.ORDER:
        v = S[s]
        if "clean" in v:
            c = v["clean"]
            rows.append([s, v["clean_window"], c["trades"], c["win%"], c["PF"], rs(c["net_rs"]),
                         v["full"]["PF"] if s != "VIX straddle" else v["insample_for_clean"]["PF"], verdict[s]])
        else:
            rows.append([s, "none", "-", "-", "-", "-", v["full"]["PF"], verdict[s]])
    story += [table(rows, [3.0 * cm, 3.4 * cm, 1.2 * cm, 1.1 * cm, 1.0 * cm, 1.6 * cm, 1.6 * cm, 3.7 * cm]),
              P("Table 2. Clean out-of-sample results. Backtest PF = the strategy's own design-period PF "
                "(straddle: the 2024-12..2026-12 window its rule was chosen on).", CAP)]
    story.append(P("3.1 Strategy by strategy", H2))
    nb = S["BANKNIFTY 1m cluster"]
    story.append(P(
        f"<b>BANKNIFTY 1m cluster - fails.</b> As requested, the test uses 200 trades: the last 200 the frozen "
        f"rules take before the design data starts ({nb['clean_window']}). Win rate 30% against 57.6% in the "
        f"backtest, PF 0.60, Rs {nb['clean']['net_rs']:+,}, a 26-trade losing streak and a Rs "
        f"{abs(nb['clean']['max_dd_rs']):,} drawdown. Before any cost the PF is {gross_pf:.2f} (backtest 1.69), "
        "and with the 10-point cost scaled to the lower index level of the time (about 27,800) it is 0.78. "
        f"By year: {', '.join(f'{k} PF {x}' for k, x in nb['clean_by_year'].items())} (trades in brackets). All "
        "289 unseen trades 2017-2020: gross PF 1.14, net PF 0.66. The edge seen since 2020-10 does not exist in "
        "the earlier data; the VIX > 13 gate and the 0.6% rule were both chosen on 2025-26 data."))
    td = S["NIFTY trend-day"]
    story.append(P(
        f"<b>NIFTY trend-day - passes.</b> 2015 was never loaded during design. The frozen rule (plain book) "
        f"takes {td['clean']['trades']} trades: win {td['clean']['win%']}%, PF {td['clean']['PF']}, "
        f"Rs {td['clean']['net_rs']:+,}, max drawdown Rs {abs(td['clean']['max_dd_rs']):,}, longest losing "
        f"streak {td['clean']['loss_streak']}. That is at least as good as the 2016-2026 backtest (PF "
        f"{td['full']['PF']}). Its 2024-26 research hold-out (rule picked on 2016-23 only) gives PF "
        f"{td['split']['PF']} on {td['split']['trades']} trades. The QUALITY book adds VIX >= 12, and VIX "
        "is not available for 2015, so it could not be tested; it was chosen on 2025-26."))
    st_ = S["VIX straddle"]
    story.append(P(
        f"<b>VIX straddle - passes in its model.</b> The rule (range 1.0 E + premium 25%) and the day filter "
        f"were chosen on 2024-12..2026-12. On the untouched 2016-10..2024-11 it makes {st_['clean']['trades']} "
        f"trades, win {st_['clean']['win%']}%, PF {st_['clean']['PF']}, Rs {st_['clean']['net_rs']:+,}, "
        f"drawdown Rs {abs(st_['clean']['max_dd_rs']):,}. But 2016, 2017 and 2018 each lose (PF "
        f"{st_['clean_by_year']['2016']}, {st_['clean_by_year']['2017']}, {st_['clean_by_year']['2018']}), "
        "and every figure is a Black-Scholes estimate at IV = VIX; an IV error of 10% flipped earlier versions "
        "of this test. The paper run's real quotes are the only real test."))
    am = S["Afternoon momentum"]
    story.append(P(
        f"<b>Afternoon momentum - semi-clean.</b> Rule chosen on 2016-23. Its 2024-26 test gives PF "
        f"{am['split']['PF']} on {am['split']['trades']} trades in index points, but that window was used to "
        "pick NIFTY NEXT 50 and MIDCAP NIFTY from six indices, so it is not fully clean. NIFTY NEXT 50 has no "
        "data before 2016. The bigger problem is tradability (Section 9)."))
    nf, sx, bc = S["NIFTY 2-candle"], S["SENSEX cluster"], S["BANKNIFTY CPR"]
    story.append(P(
        "<b>NIFTY 2-candle, SENSEX cluster, BANKNIFTY CPR - not testable.</b> Their filters were chosen on the "
        "whole 2016-2026 history, and the inputs they need (India VIX, NIFTY 50 / bank stock VWAP and breadth, "
        "SENSEX) do not exist before 2016 at the broker. The only unseen data is the days since each was "
        f"frozen: NIFTY 2-candle after 2026-11-12, {nf['forward']['trades']} trades, Rs "
        f"{nf['forward']['net_rs']:+,}; BANKNIFTY CPR after 2026-11-26, {bc['forward']['trades']} trades, Rs "
        f"{bc['forward']['net_rs']:+,}; SENSEX cluster changed on 2026-12-04, no trades since. That is too few "
        "trades to judge anything. Earlier robustness tests on NIFTY 2-candle and BANKNIFTY CPR (random entry, "
        "bar shuffle, noise, walk-forward, PBO) showed a real but partly tuned edge, and NIFTY 2-candle's profit "
        f"is concentrated after 2023 (2023-26 PF {nf['split']['PF']} vs about 1.3 before). For these three, "
        "forward trading is the out-of-sample test: compare the live journal with the backtest ranges at "
        "40 trades."))
    rows = [["Strategy", "Research split", "Trades", "PF", "Net Rs", "Contaminated by later tuning?"]]
    cont = {"NIFTY 2-candle": "Yes (all filters on full history)", "SENSEX cluster": "Yes (box, trail, 0.6%)",
            "BANKNIFTY CPR": "Yes (VIX band 11-26)", "BANKNIFTY 1m cluster": "Yes (VIX>13, 0.6% on 2025-26)",
            "NIFTY trend-day": "No (plain book)", "Afternoon momentum": "Partly (index choice)",
            "VIX straddle": "No"}
    for s in A.ORDER:
        v = S[s]
        rows.append([s, v["split_window"], v["split"]["trades"], v["split"]["PF"], rs(v["split"]["net_rs"]),
                     cont[s]])
    story += [table(rows, [3.2 * cm, 4.0 * cm, 1.3 * cm, 1.1 * cm, 2.0 * cm, 5.0 * cm]),
              P("Table 3. Each strategy's research hold-out window, for reference.", CAP)]

    # ------------------------------------------------------------------ 4. Monte Carlo
    story.append(P("4. Monte Carlo simulation", H1))
    story.append(P(
        "For each strategy the trades of 2020-10..2026-12 were (a) shuffled into 10,000 random orders, which "
        "keeps the same trades and total but changes the path, and (b) bootstrapped with replacement, which "
        "also varies which trades occur. The combined book is resampled by whole days (each draw keeps all "
        "seven P&amp;Ls of a day together, so same-day correlation is preserved), again 10,000 paths."))
    rows = [["Strategy", "Trades", "Backtest DD", "Shuffle DD p50", "p95", "p99", "Boot DD p99",
             "Loss streak actual", "Streak p95", "p99", "Boot P(loss)"]]
    for s in A.ORDER:
        m = R["mc_trades"][s]
        rows.append([s, C["per_strategy_window"][s]["trades"], rs(m["actual_dd"]), rs(m["dd_p50"]),
                     rs(m["dd_p95"]), rs(m["dd_p99"]), rs(m["boot_dd_p99"]), m["actual_streak"],
                     m["streak_p95"], m["streak_p99"], f"{m['boot_loss_prob%']}%"])
    story += [table(rows, [3.0 * cm, 1.1 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm, 1.3 * cm,
                           1.2 * cm, 0.9 * cm, 1.4 * cm], fs=7),
              P("Table 4. Per-strategy Monte Carlo, Rs per lot. DD = maximum drawdown; p95 / p99 are the "
                "drawdowns that 5% / 1% of paths exceed. Boot P(loss) = share of bootstrap paths ending below "
                "zero.", CAP)]
    story.append(P(
        f"<b>Combined book.</b> Backtest maximum drawdown Rs {abs(MP['actual_dd']):,}. Day shuffle: median "
        f"Rs {abs(MP['shuffle_dd_p50']):,}, p95 Rs {abs(MP['shuffle_dd_p95']):,}, p99 Rs "
        f"{abs(MP['shuffle_dd_p99']):,}. Day bootstrap: p95 Rs {abs(MP['boot_dd_p95']):,}, p99 Rs "
        f"{abs(MP['boot_dd_p99']):,}. The worst 21-trading-day stretch has a median of Rs "
        f"{abs(MP['worst_21day_p50']):,} and a p95 of Rs {abs(MP['worst_21day_p95']):,}. The longest run of "
        f"losing days was {MP['losing_day_streak_actual']}; 5% of shuffled paths reach "
        f"{MP['losing_day_streak_p95']}. No bootstrap path ended below zero over the 6.2 years. Plan for a "
        "drawdown about 1.5-1.75 times the backtest's, not the backtest figure itself."))
    story.append(fig("fig_mc_dd.png", 15, "Figure 1. Distribution of the combined maximum drawdown over 10,000 "
                                          "day-bootstrap paths (all seven, index points)."))
    story.append(P(
        "Two strategies stand out. BANKNIFTY 1m cluster's bootstrap ends below zero in "
        f"{R['mc_trades']['BANKNIFTY 1m cluster']['boot_loss_prob%']}% of paths even on its own (in-sample) "
        "trades, and its p99 drawdown (Rs 1.53 lakh) is three times its profit per year. NIFTY trend-day's "
        "backtest drawdown (Rs 47k) is lucky: the median shuffled path is Rs 72k and the p99 Rs 1.35 lakh."))

    # ------------------------------------------------------------------ 5. correlation
    story.append(P("5. Strategy correlation: diversification or the same trade?", H1))
    story.append(P(
        f"Daily P&amp;L correlation (zero on no-trade days) averages {CO['avg_daily_corr']:.2f} across the 21 "
        f"pairs; no pair exceeds 0.33. The sum of the seven individual drawdowns over the window is Rs "
        f"{abs(CO['sum_individual_dd']):,}; the combined drawdown is Rs {abs(CO['combined_dd']):,}, "
        f"{abs(CO['combined_dd']) / abs(CO['sum_individual_dd']) * 100:.0f}% of that sum. The book "
        "diversifies. Two cautions:"))
    story.append(P(
        "<b>(i) The trend strategies agree when they meet.</b> On days both trade, NIFTY 2-candle and "
        "trend-day go the same way 86% of the time (correlation 0.69 on those days), trend-day and afternoon "
        "momentum 91% (0.41), NIFTY 2-candle and SENSEX cluster 63% (0.74). Their low overall correlation "
        "comes from trading on different days, not from different bets. On a strong one-way day they win "
        "or lose together. <b>(ii) The straddle is the hedge.</b> It is negatively correlated with every "
        "directional strategy (-0.16 to -0.22 overall, -0.35 to -0.49 on shared days): it loses on trend days, "
        "which is when the trend strategies win. BANKNIFTY CPR (a fade) is uncorrelated with everything."))
    story.append(fig("fig_corr.png", 11, "Figure 2. Daily P&amp;L correlation, 2020-10..2026-12."))
    rows = [["Pair", "Days both", "Overlap %", "Same dir. %", "Daily corr", "Monthly corr", "Corr on shared days"]]
    for p in sorted(CO["pairs"], key=lambda x: -(x["corr_on_shared_days"] or 0)):
        rows.append([f"{A.SHORT[p['a']]} / {A.SHORT[p['b']]}", p["days_both"], p["overlap%_of_smaller"],
                     p["same_direction%"] if p["same_direction%"] is not None else "-", p["daily_corr"],
                     p["monthly_corr"], p["corr_on_shared_days"]])
    story += [table(rows, [3.0 * cm, 1.8 * cm, 1.8 * cm, 2.0 * cm, 1.8 * cm, 2.0 * cm, 3.0 * cm]),
              P("Table 5. Pairwise overlap. Overlap % = shared trading days / trading days of the less active "
                "strategy. Same dir. = first trade of the day in the same direction.", CAP)]

    # ------------------------------------------------------------------ 6. combined
    story.append(P("6. Combined performance", H1))
    rows = [["Measure", "Value"],
            ["Window", "2020-10-01 .. 2026-12-04 (75 months, 1,612 business days)"],
            ["Trades", f"{C['trades']:,}"],
            ["Combined profit factor (trades)", C["trade_PF"]],
            ["Combined profit factor (days)", C["day_PF"]],
            ["Net profit, 1 lot each", f"Rs {C['net_rs']:,} (Rs {C['net_rs'] / 6.18 / 1e5:.2f} lakh a year)"],
            ["Maximum drawdown", f"Rs {abs(C['max_dd_rs']):,} (trough {C['max_dd_when']})"],
            ["Monte Carlo drawdown p95 / p99", f"Rs {abs(MP['boot_dd_p95']):,} / Rs {abs(MP['boot_dd_p99']):,}"],
            ["Profitable months", f"{C['months_positive']} of {C['months']} ({C['months_positive%']}%)"],
            ["Average / median month", f"Rs {C['avg_month']:,} / Rs {C['median_month']:,}"],
            ["Best month", f"{C['best_month'][0]}: Rs {C['best_month'][1]:,}"],
            ["Worst month", f"{C['worst_month'][0]}: Rs {C['worst_month'][1]:,} (4 trading days only)"]]
    story += [table(rows, [6 * cm, 10.5 * cm], zebra=True),
              P("Table 6. Combined book, all seven, index points, 1 lot each.", CAP)]
    story.append(fig("fig_equity_combined.png", 16.5,
                     "Figure 3. Combined equity curve and drawdown, all seven strategies, 1 lot each."))
    story.append(fig("fig_equity_each.png", 16.5,
                     "Figure 4. Each strategy over its own full history (straddle in modelled premium)."))
    rows = [["Strategy", "Trades", "Win %", "PF", "Net Rs", "Max DD", "Months +%"]]
    for s in A.ORDER:
        x = C["per_strategy_window"][s]
        rows.append([s, x["trades"], x["win%"], x["PF"], rs(x["net_rs"]), rs(x["max_dd_rs"]),
                     C["monthly_positive_by_strategy%"][s]])
    story += [table(rows, [3.6 * cm, 1.4 * cm, 1.4 * cm, 1.2 * cm, 2.4 * cm, 2.2 * cm, 1.8 * cm]),
              P("Table 7. Each strategy inside the combined window. Months +% = share of months it made "
                "money (months with no trade count as not profitable).", CAP)]
    story.append(P("6.1 Monthly profitability", H2))
    mt = pd.read_csv(OUT / "monthly_by_strategy.csv", index_col=0)["TOTAL"]
    mt.index = pd.PeriodIndex(mt.index, freq="M")
    rows = [["Year"] + ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
                        "Year"]]
    for y in sorted(set(mt.index.year)):
        r = [str(y)]
        for m in range(1, 13):
            k = pd.Period(f"{y}-{m:02d}", freq="M")
            v = f"{mt[k] / 1e3:+.0f}k" if k in mt.index else ""
            r.append(f"<font color='#b0243c'>{v}</font>" if v.startswith("-") else v)
        r.append(f"{mt[mt.index.year == y].sum() / 1e5:+.2f}L")
        rows.append(r)
    tb = table(rows, [1.1 * cm] + [1.12 * cm] * 12 + [1.4 * cm])
    story += [tb, P("Table 8. Combined P&amp;L by month, Rs thousand (red = losing month). December 2026 has "
                    "4 days.", CAP)]
    story.append(fig("fig_monthly.png", 16.5, "Figure 5. Combined P&amp;L by month."))

    # ------------------------------------------------------------------ 7. together days
    story.append(P("7. Days when three or more strategies failed together", H1))
    loss_by = {r["losers"]: r for r in T["loss_by_count"]}
    story.append(P(
        f"In the combined window (1,612 days), <b>{T['loss_days']} days</b> had three or more strategies "
        f"losing on the same day: {loss_by[3]['days']} days with three losers, {loss_by[4]['days']} with four "
        f"and {loss_by.get(5, {'days': 0})['days']} with five; no day had six or seven losers. On those "
        f"{T['loss_days']} days the losing strategies lost Rs {abs(T['loss_days_loss_only']):,} in total, the "
        f"strategies that won on the same days made Rs {T['loss_days_profit_same_day']:,}, and the net was "
        f"<b>Rs {T['loss_days_net']:,}</b> (average Rs {T['loss_days_avg']:,} a day). The worst day was "
        "2026-05-04, when five strategies lost together: Rs -33,443."))
    win_by = {r["winners"]: r for r in T["win_by_count"]}
    story.append(P(
        f"<b>The profit side.</b> The mirror case is more common: <b>{T['win_days']} days</b> had three or "
        f"more strategies winning together ({win_by[3]['days']} with three, {win_by[4]['days']} with four, "
        f"{win_by[5]['days']} with five, {win_by.get(6, {'days': 0})['days']} with six), netting <b>Rs "
        f"{T['win_days_net']:,}</b>. These clustered days decide the book. They are only 27% of days, yet the "
        f"{T['win_days']} good ones make 105% of the total profit (Rs {T['all_days_net']:,}) and the "
        f"{T['loss_days']} bad ones take 39% of it back. Over the full 2016-2026 history (fewer strategies "
        f"before 2020-10) the counts are {R['together_full']['loss_days']} loss days (Rs "
        f"{R['together_full']['loss_days_net']:,}) and {R['together_full']['win_days']} win days (Rs "
        f"{R['together_full']['win_days_net']:,})."))
    rows = [["Losers on the day", "Days", "Net Rs", "Worst day", "Best day"]]
    for r in T["loss_by_count"]:
        rows.append([r["losers"], r["days"], rs(r["net"]), rs(r["worst"]), rs(r["best"])])
    rows2 = [["Winners on the day", "Days", "Net Rs", "Worst day", "Best day"]]
    for r in T["win_by_count"]:
        rows2.append([r["winners"], r["days"], rs(r["net"]), rs(r["worst"]), rs(r["best"])])
    story += [table(rows, [3.2 * cm, 1.6 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm]), Spacer(1, 4),
              table(rows2, [3.2 * cm, 1.6 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm]),
              P("Table 9. Clustered days by number of strategies losing (top) and winning (bottom).", CAP)]
    rows = [["Year", "3+ loss days", "Net Rs"]] + [[r["y"], r["days"], rs(r["net"])] for r in T["by_year_loss"]]
    story += [table(rows, [2 * cm, 2.6 * cm, 3 * cm]),
              P("Table 10. Three-plus loss days by year (2020 = Oct-Dec only, 2026 = to 4 Dec).", CAP)]
    rows = [["Date", "Losers", "Lost", "Won", "Loss Rs", "Profit Rs", "Day net Rs"]]
    for d in T["worst_loss_days"]:
        rows.append([d["date"], d["losers"], d["lost_by"], d["won_by"] or "-", rs(d["loss_rs"]),
                     rs(d["profit_rs"]), rs(d["day_net_rs"])])
    story += [table(rows, [1.9 * cm, 1.2 * cm, 4.6 * cm, 2.4 * cm, 1.9 * cm, 1.8 * cm, 2.0 * cm]),
              P("Table 11. The 15 worst three-plus loss days. All 180 are listed in Appendix A.", CAP)]
    story.append(P(
        "The pattern in Table 11 is consistent: trend-day and afternoon momentum appear on almost every bad "
        "day, often with the straddle. These are choppy days where a midday breakout reverses (both momentum "
        "strategies stop out) while the range still breaks once (straddle stop). That is the main joint "
        "risk in the book."))

    # ------------------------------------------------------------------ 8. capital
    story.append(P("8. Capital requirements and simultaneous positions", H1))
    pl = CAPI["per_lot"]
    rows = [["Strategy", "Instrument (1 lot)", "Capital per lot, Rs"]]
    inst = {"NIFTY 2-candle": "100-pt ITM weekly CE/PE, lot 65 (avg of CE 15.5k, PE 10.0k)",
            "SENSEX cluster": "100-pt ITM weekly, lot 20", "BANKNIFTY CPR": "200-pt ITM monthly, lot 30",
            "BANKNIFTY 1m cluster": "200-pt ITM monthly, lot 30", "NIFTY trend-day": "100-pt ITM weekly, lot 65",
            "Afternoon momentum": "ATM monthly: NXT50 lot 25 (43.5k) or MIDCP lot 120 (34.7k)",
            "VIX straddle": "Short ATM CE + PE, broker margin (MIS)"}
    for s in A.ORDER:
        rows.append([s, inst[s], f"{pl[s]:,}"])
    story += [table(rows, [3.4 * cm, 9.0 * cm, 3.4 * cm]),
              P("Table 12. Capital blocked per lot at the 4 Dec 2026 close (real broker quotes; straddle margin "
                "from the broker margin API: Rs 2,21,154). Option premiums move with VIX and days to expiry.",
                CAP)]
    dist = CAPI["days_by_max_open"]
    story.append(P(
        f"Replaying entry and exit times over 2020-10..2026-12, the most positions open at once was "
        f"<b>{CAPI['max_open_positions']}</b> (on {dist.get('6', dist.get(6, 0))} days). On a typical trading "
        f"day the peak was 2-3 open positions; {CAPI['share_days_3plus_open%']}% of trading days reached 3 or "
        f"more. Peak capital blocked at one moment: <b>Rs {CAPI['max_capital_blocked']:,}</b> "
        f"({CAPI['max_capital_when'][:16]}); 95% of days stay below Rs {CAPI['p95_daily_peak_capital']:,} and "
        f"the median day's peak is Rs {CAPI['median_daily_peak_capital']:,}. The straddle margin is more than "
        "half of it."))
    rows = [["Max positions open during the day", "1", "2", "3", "4", "5", "6"],
            ["Number of trading days"] + [str(dist.get(str(k), dist.get(k, 0))) for k in range(1, 7)]]
    story += [table(rows, [5.5 * cm] + [1.6 * cm] * 6, zebra=False),
              P("Table 13. Simultaneous positions, all seven.", CAP)]
    need_a = CAPI["max_capital_blocked"] + abs(MP["boot_dd_p99"])
    need_d = cap_d["max_capital_blocked"] + abs(SC["D. Five: without afternoon momentum and BANKNIFTY 1m"]
                                                ["mc_dd_p99"])
    story.append(P(
        f"<b>Suggested account size</b> = peak capital blocked + the 99th-percentile Monte Carlo drawdown, so "
        f"that the worst simulated losing stretch never stops the next trade being placed. All seven, 1 lot "
        f"each: Rs {CAPI['max_capital_blocked'] / 1e5:.2f}L + Rs {abs(MP['boot_dd_p99']) / 1e5:.2f}L = "
        f"<b>about Rs {need_a / 1e5:.1f} lakh</b>. The five strategies without afternoon momentum and "
        f"BANKNIFTY 1m: Rs {cap_d['max_capital_blocked'] / 1e5:.2f}L (max {cap_d['max_open_positions']} open) + "
        f"Rs {abs(SC['D. Five: without afternoon momentum and BANKNIFTY 1m']['mc_dd_p99']) / 1e5:.2f}L = "
        f"<b>about Rs {need_d / 1e5:.1f} lakh</b>. Without the straddle the peak block falls by Rs 2.2 lakh. "
        "These are minimums; they assume 1 lot and no growth in premium or margin."))

    # ------------------------------------------------------------------ 9. sensitivity
    story.append(P("9. Sensitivity: option spreads and the failed strategies", H1))
    story.append(P(
        "Afternoon momentum makes Rs 16.0 lakh of the combined Rs 38.9 lakh in index points. But its edge is "
        "only 0.05-0.09% of the index a trade, and its options are thin: in the 6 Dec snapshot NIFTY NEXT 50 "
        "options were effectively untradeable (CE bid 1,301 / ask 1,804) and MIDCAP NIFTY spreads were 3-6% "
        "of premium. Valued with the option model, its 2016-2026 total is Rs +20.4L in index points, Rs +5.7L "
        "at a 1% spread a side and Rs -9.4L at 3%. The scenarios below change no rule. They only change how "
        "afternoon momentum is valued, or leave out the strategies that failed the tests above."))
    rows = [["Scenario", "Trades", "Trade PF", "Day PF", "Net Rs", "Per year", "Max DD", "MC DD p99",
             "Months +%"]]
    for k, v in SC.items():
        rows.append([k, v["trades"], v["trade_PF"], v["day_PF"], rs(v["net_rs"], True), rs(v["net_per_year"], True),
                     rs(v["max_dd_rs"]), rs(v["mc_dd_p99"]), v["months_positive%"]])
    story += [table(rows, [5.4 * cm, 1.1 * cm, 1.2 * cm, 1.1 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm, 1.7 * cm,
                           1.3 * cm]),
              P("Table 14. Combined book under each scenario, 2020-10..2026-12, 1 lot each.", CAP)]
    story.append(fig("fig_scenarios.png", 16.5, "Figure 6. Combined equity under the scenarios of Table 14."))
    story.append(P(
        "Scenario D (dropping the two strategies that fail a test) keeps a trade PF of 1.55, halves the "
        "drawdown (Rs 52k against Rs 1.16L), raises profitable months to 85% and still earns about Rs 3.5 "
        "lakh a year per lot. At realistic spreads (C), afternoon momentum is a cost to the book, not a "
        "source of profit: PF falls to 1.23 and the p99 drawdown rises to Rs 3.1 lakh."))

    # ------------------------------------------------------------------ 10. conclusions
    story.append(P("10. Conclusions", H1))
    concl = [
        "<b>Freeze held.</b> No rule was changed; every number here comes from the hashed scripts.",
        "<b>Out-of-sample: only three of seven can be tested.</b> NIFTY trend-day passes on 2015 "
        "(PF 1.76) and on its 2016-23 / 2024-26 split. The VIX straddle passes on 2016-24 in its model "
        "(PF 1.30) but lost each year 2016-18, and real quotes from the paper run still have to confirm it. "
        "BANKNIFTY 1m cluster fails clearly (PF 0.60 on 200 trades, 1.04 before costs) and should stay paper.",
        "<b>NIFTY 2-candle, SENSEX cluster and BANKNIFTY CPR cannot be validated on history.</b> Their only "
        "out-of-sample test is live trading: keep the 40-trade journal and compare it with the Monte Carlo "
        "bands in Table 4.",
        "<b>Monte Carlo:</b> expect a combined drawdown of Rs 1.7-2.0 lakh at 1 lot each (p95-p99), against "
        "Rs 1.16 lakh in the backtest; single strategies can go 11-18 losses in a row.",
        "<b>Diversification is real but partly an illusion of timing:</b> average correlation 0.04 and a "
        "combined drawdown 33% of the sum of individual drawdowns, but the four trend strategies take the "
        "same direction on most shared days. The straddle and BANKNIFTY CPR are the real diversifiers.",
        f"<b>Joint failure days:</b> {T['loss_days']} days with 3+ strategies losing together, net Rs "
        f"{T['loss_days_net']:,} (worst Rs -33,443); {T['win_days']} days with 3+ winning together, net Rs "
        f"{T['win_days_net']:,}.",
        f"<b>Capital:</b> up to {CAPI['max_open_positions']} positions at once and a peak of Rs "
        f"{CAPI['max_capital_blocked'] / 1e5:.1f} lakh blocked with all seven (Rs 2.2 lakh of it straddle "
        f"margin). Hold about Rs {need_a / 1e5:.1f} lakh for all seven at 1 lot, or about Rs "
        f"{need_d / 1e5:.1f} lakh for the five in scenario D.",
        "<b>Afternoon momentum's backtest profit depends on fills it is unlikely to get.</b> Decide it on the "
        "paper run's logged spreads, not on index points.",
    ]
    for c in concl:
        story.append(P("- " + c))
    story.append(P(
        "<b>Limitations.</b> Index-point valuation (no option premium slippage or theta, except the straddle "
        "model and the afternoon spread scenarios); 1 lot fixed; broker history only (no pre-2015 data, "
        "and no pre-2016 VIX, SENSEX or stock data); breadth uses today's NIFTY 50 list for every year; "
        "Monte Carlo resampling assumes days are independent, which understates volatility clustering."))
    story.append(P(
        "<b>Reproduce.</b> backtesting/seven_strats/: freeze.py check, fetch_oos.py, build_trades.py all, "
        "analysis.py, report.py. Outputs in out/ (trades_is.pkl, trades_oos.pkl, results.json, "
        "together_days.csv, monthly_by_strategy.csv).", SMALL))

    # ------------------------------------------------------------------ appendix
    story.append(PageBreak())
    story.append(P("Appendix A. Every day with three or more strategies losing, 2020-10..2026-12", H1))
    td_ = pd.read_csv(OUT / "together_days.csv")
    td_ = td_[td_.losers >= 3].sort_values("date")
    rows = [["Date", "Losers", "Lost", "Won", "Loss Rs", "Profit Rs", "Day net Rs"]]
    for r in td_.itertuples():
        rows.append([r.date, r.losers, r.lost_by, r.won_by if isinstance(r.won_by, str) else "-",
                     rs(r.loss_rs), rs(r.profit_rs), rs(r.day_net_rs)])
    rows.append(["TOTAL", f"{len(td_)} days", "", "", rs(td_.loss_rs.sum()), rs(td_.profit_rs.sum()),
                 rs(td_.day_net_rs.sum())])
    story += [table(rows, [1.9 * cm, 1.2 * cm, 4.6 * cm, 2.4 * cm, 1.9 * cm, 1.8 * cm, 2.0 * cm],
                    bold_last=True)]

    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Seven-strategy robustness study",
                            author="OpenAlgo research")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    sys.stdout.write(f"{PDF}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Out-of-sample, Monte Carlo, correlation, combined and capital analysis of the seven frozen strategies.

Reads out/trades_is.pkl and out/trades_oos.pkl (build_trades.py) and out/quotes_20261204.json (real
Friday-close option prices per lot) and writes out/results.json, out/*.csv and out/fig_*.png.

Run: uv run python backtesting/seven_strats/analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RNG = np.random.default_rng(20261206)
N_MC = 10_000
ORDER = ["NIFTY 2-candle", "SENSEX cluster", "BANKNIFTY CPR", "BANKNIFTY 1m cluster", "NIFTY trend-day",
         "Afternoon momentum", "VIX straddle"]
SHORT = {"NIFTY 2-candle": "NF2C", "SENSEX cluster": "SXCL", "BANKNIFTY CPR": "BNCPR",
         "BANKNIFTY 1m cluster": "BN1M", "NIFTY trend-day": "NFTD", "Afternoon momentum": "AFTM",
         "VIX straddle": "STRD"}
COMMON = (pd.Timestamp("2020-10-01"), pd.Timestamp("2026-12-04"))   # every one of the seven has data

# Where each strategy's rules came from, and what history it never saw.
DEV = {
    "NIFTY 2-candle": {"freeze": "2026-11-12", "clean": None,
                       "split": ("2023-01-01", "2026-11-12"),
                       "note": "Filters (slope, past-line, colour, VIX, start time) chosen on all of "
                               "2016-10..2026-11; no untouched history exists. Forward days only."},
    "SENSEX cluster": {"freeze": "2026-12-04", "clean": None,
                       "split": ("2023-01-01", "2026-12-01"),
                       "note": "Filter A chosen on 2016-22 (test 2023-26), but box, 12:30, close-location, "
                               "trail and 0.6% rule were added later on the full history. No clean data; "
                               "SENSEX 5m history starts 2016-10."},
    "BANKNIFTY CPR": {"freeze": "2026-11-26", "clean": None,
                      "split": ("2023-01-01", "2026-11-26"),
                      "note": "Rules chosen 2016-22, judged 2023-26; VIX 12-25 band added 2026-11-26 on the "
                              "full history. Six-bank VWAP and VIX not available before 2016."},
    "BANKNIFTY 1m cluster": {"freeze": "2026-12-04", "clean": ("2017-01-01", "2020-09-30"),
                             "split": ("2024-01-01", "2026-11-30"),
                             "note": "Built on 1m data 2020-10..2026-11. 2017-01..2020-09 1m history was "
                                     "fetched for this study and never seen. Last 200 trades used."},
    "NIFTY trend-day": {"freeze": "2026-12-05", "clean": ("2015-01-01", "2015-12-31"),
                        "split": ("2024-01-01", "2026-12-04"),
                        "note": "Plain book chosen on train 2016-23 only (test 2024-26 kept aside), and "
                                "2015 NIFTY 5m was fetched for this study and never seen."},
    "Afternoon momentum": {"freeze": "2026-12-06", "clean": None,
                           "split": ("2024-01-01", "2026-12-04"),
                           "note": "Rule chosen on train 2016-23; test 2024-26 was used to pick the two "
                                   "indices, so it is only semi-clean. No pre-2016 NXT50 / MIDCP data."},
    "VIX straddle": {"freeze": "2026-12-06", "clean": ("2016-10-01", "2024-11-30"),
                     "split": ("2016-10-01", "2024-11-30"),
                     "note": "Rule and day filter chosen on 2024-12..2026-12; 2016-10..2024-11 untouched. "
                             "Premiums are Black-Scholes at IV = VIX (no real option history)."},
}
OOS_TRADES_CAP = {"BANKNIFTY 1m cluster": 200}


def pf(x) -> float:
    x = np.asarray(x, float)
    lo = -x[x < 0].sum()
    return float(x[x > 0].sum() / lo) if lo > 0 else float("inf")


def max_dd(x) -> float:
    c = np.cumsum(np.asarray(x, float))
    return float((c - np.maximum.accumulate(np.r_[0.0, c])[1:]).min()) if len(c) else 0.0


def longest_loss_streak(x) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def stats(x: pd.Series, weeks: float | None = None) -> dict:
    x = pd.Series(x, dtype=float)
    d = {"trades": int(len(x)), "win%": round(float((x > 0).mean() * 100), 1) if len(x) else None,
         "PF": round(pf(x), 2) if len(x) else None, "net_rs": round(float(x.sum())),
         "avg_rs": round(float(x.mean())) if len(x) else None, "max_dd_rs": round(max_dd(x)),
         "loss_streak": longest_loss_streak(x)}
    if weeks:
        d["per_week"] = round(len(x) / weeks, 2)
    return d


# ----------------------------------------------------------------------------- 1. per strategy + OOS
def per_strategy(t: pd.DataFrame, oos: pd.DataFrame) -> dict:
    res = {}
    for s in ORDER:
        g = t[t.strategy == s].sort_values("t_in")
        span_w = (g.date.max() - g.date.min()).days / 7
        info = DEV[s]
        r = {"full": stats(g.rs, span_w), "first": str(g.date.min().date()), "last": str(g.date.max().date()),
             "note": info["note"], "freeze": info["freeze"]}
        a, b = info["split"]
        sp = g[(g.date >= a) & (g.date <= b)]
        r["split_window"] = f"{a}..{b}"
        r["split"] = stats(sp.rs)
        fw = g[g.date > info["freeze"]]
        r["forward"] = stats(fw.rs)
        r["forward_window"] = f"after {info['freeze']}"
        if info["clean"]:
            a, b = info["clean"]
            src = oos if s in set(oos.strategy) else t
            c = src[(src.strategy == s) & (src.date >= a) & (src.date <= b)].sort_values("t_in")
            cap = OOS_TRADES_CAP.get(s)
            if cap and len(c) > cap:
                c = c.iloc[-cap:]
            r["clean_window"] = f"{c.date.min().date()}..{c.date.max().date()}" if len(c) else f"{a}..{b}"
            r["clean"] = stats(c.rs)
            yr = c.groupby(c.date.dt.year).rs.agg(lambda x: f"{pf(x):.2f} ({len(x)})")
            r["clean_by_year"] = yr.to_dict()
            insample = g if s != "VIX straddle" else g[g.date > b]
            r["insample_for_clean"] = stats(insample.rs)
        res[s] = r
    return res


# ----------------------------------------------------------------------------- 2. Monte Carlo
def mc_trades(x: np.ndarray) -> dict:
    """Shuffle the trade order N_MC times (same trades, new sequence) and bootstrap with replacement."""
    n = len(x)
    dd, st, dd_b, end_b = np.empty(N_MC), np.empty(N_MC), np.empty(N_MC), np.empty(N_MC)
    for i in range(N_MC):
        p = RNG.permutation(x)
        dd[i], st[i] = max_dd(p), longest_loss_streak(p)
        b = x[RNG.integers(0, n, n)]
        dd_b[i], end_b[i] = max_dd(b), b.sum()
    q = lambda a, v: round(float(np.percentile(a, v)))  # noqa: E731
    return {"actual_dd": round(max_dd(x)), "actual_streak": longest_loss_streak(x),
            "dd_p50": q(dd, 50), "dd_p95": q(dd, 5), "dd_p99": q(dd, 1),
            "streak_p50": q(st, 50), "streak_p95": q(st, 95), "streak_p99": q(st, 99),
            "boot_dd_p95": q(dd_b, 5), "boot_dd_p99": q(dd_b, 1),
            "boot_net_p5": q(end_b, 5), "boot_net_p50": q(end_b, 50), "boot_loss_prob%": round(
                float((end_b <= 0).mean() * 100), 2)}


def mc_portfolio(daily: pd.DataFrame) -> dict:
    """Day-block bootstrap of the combined book: each draw keeps a whole day's seven P&Ls together, so
    same-day correlation is preserved. Also shuffle the day order."""
    tot = daily.sum(axis=1).to_numpy()
    n = len(tot)
    dd, dd_s, end, worst_m, streak = (np.empty(N_MC) for _ in range(5))
    for i in range(N_MC):
        b = tot[RNG.integers(0, n, n)]
        dd[i], end[i] = max_dd(b), b.sum()
        worst_m[i] = b[: n // 21 * 21].reshape(-1, 21).sum(axis=1).min()
        p = RNG.permutation(tot)
        dd_s[i] = max_dd(p)
        streak[i] = longest_loss_streak(p[p != 0])
    q = lambda a, v: round(float(np.percentile(a, v)))  # noqa: E731
    return {"days": n, "actual_dd": round(max_dd(tot)), "shuffle_dd_p50": q(dd_s, 50),
            "shuffle_dd_p95": q(dd_s, 5), "shuffle_dd_p99": q(dd_s, 1),
            "boot_dd_p50": q(dd, 50), "boot_dd_p95": q(dd, 5), "boot_dd_p99": q(dd, 1),
            "boot_net_p5": q(end, 5), "boot_net_p50": q(end, 50), "boot_net_p95": q(end, 95),
            "boot_loss_prob%": round(float((end <= 0).mean() * 100), 2),
            "worst_21day_p50": q(worst_m, 50), "worst_21day_p95": q(worst_m, 5),
            "losing_day_streak_actual": longest_loss_streak(tot[tot != 0]),
            "losing_day_streak_p95": q(streak, 95), "_dd_samples": dd.tolist()[:4000]}


# ----------------------------------------------------------------------------- 3. correlation
def correlation(t: pd.DataFrame, daily: pd.DataFrame) -> dict:
    d_corr = daily.corr().round(2)
    m = daily.groupby(daily.index.to_period("M")).sum()
    m_corr = m.corr().round(2)
    active = {s: set(t[t.strategy == s].date) for s in ORDER}
    first_dir = (t[t.dir.isin(["long", "short"])].sort_values("t_in").groupby(["strategy", "date"]).dir.first())
    pairs = []
    for i, a in enumerate(ORDER):
        for b in ORDER[i + 1:]:
            both = active[a] & active[b]
            share = len(both) / max(1, min(len(active[a]), len(active[b])))
            same = None
            if a != "VIX straddle" and b != "VIX straddle" and both:
                da = first_dir.loc[a].reindex(sorted(both))
                db = first_dir.loc[b].reindex(sorted(both))
                ok = da.notna() & db.notna()
                same = round(float((da[ok] == db[ok]).mean() * 100), 1) if ok.any() else None
            x, y = daily.loc[sorted(both), a], daily.loc[sorted(both), b]
            pairs.append({"a": a, "b": b, "days_both": len(both), "overlap%_of_smaller": round(share * 100, 1),
                          "same_direction%": same, "daily_corr": float(d_corr.loc[a, b]),
                          "monthly_corr": float(m_corr.loc[a, b]),
                          "corr_on_shared_days": round(float(x.corr(y)), 2) if len(both) > 5 else None})
    avg = (d_corr.to_numpy()[np.triu_indices(len(ORDER), 1)]).mean()
    # diversification: combined DD vs sum of individual DDs on the same window
    ind_dd = {s: max_dd(daily[s].to_numpy()) for s in ORDER}
    return {"daily": d_corr.to_dict(), "monthly": m_corr.to_dict(), "pairs": pairs,
            "avg_daily_corr": round(float(avg), 3), "individual_dd": {k: round(v) for k, v in ind_dd.items()},
            "sum_individual_dd": round(sum(ind_dd.values())),
            "combined_dd": round(max_dd(daily.sum(axis=1).to_numpy()))}


# ----------------------------------------------------------------------------- 4. capital / concurrency
def capital(t: pd.DataFrame) -> dict:
    q = json.loads((OUT / "quotes_20261204.json").read_text())
    ce = lambda k: q[k]["ltp"] * q[k]["lot"]  # noqa: E731
    per_lot = {  # Rs blocked by 1 lot, Friday 2026-12-04 close
        "NIFTY 2-candle": (ce("NIFTY_ITM2_CE") + ce("NIFTY_ITM2_PE")) / 2,
        "SENSEX cluster": ce("SENSEX_ITM1_CE"),
        "BANKNIFTY CPR": ce("BANKNIFTY_ITM2_CE"),
        "BANKNIFTY 1m cluster": ce("BANKNIFTY_ITM2_CE"),
        "NIFTY trend-day": (ce("NIFTY_ITM2_CE") + ce("NIFTY_ITM2_PE")) / 2,
        "Afternoon momentum": (ce("NIFTYNXT50_ATM_CE") + ce("MIDCPNIFTY_ATM_CE")) / 2,
        "VIX straddle": 221154.44,   # broker margin for 1 lot short ATM straddle, MIS, 2026-12-04
    }
    leg_cost = {"NIFTYNXT50": ce("NIFTYNXT50_ATM_CE"), "MIDCPNIFTY": ce("MIDCPNIFTY_ATM_CE")}
    w = t[(t.date >= COMMON[0]) & (t.date <= COMMON[1])].copy()
    w["cap"] = w.strategy.map(per_lot)
    am = w.strategy.eq("Afternoon momentum") & w.get("leg").notna()
    w.loc[am, "cap"] = w.loc[am, "leg"].map(leg_cost)
    ev = pd.concat([pd.DataFrame({"t": w.t_in, "n": 1, "c": w.cap}),
                    pd.DataFrame({"t": w.t_out, "n": -1, "c": -w.cap})]).sort_values(["t", "n"])
    ev["open"] = ev.n.cumsum()
    ev["capital"] = ev.c.cumsum()
    ev["day"] = ev.t.dt.normalize()
    day_max = ev.groupby("day").agg(open=("open", "max"), capital=("capital", "max"))
    dist = day_max.open.value_counts().sort_index()
    trading_days = w.date.nunique()
    ev = ev.reset_index(drop=True)
    top = ev.loc[ev.capital.idxmax()]
    return {"per_lot": {k: round(v) for k, v in per_lot.items()},
            "max_open_positions": int(ev.open.max()),
            "max_capital_blocked": round(float(ev.capital.max())), "max_capital_when": str(top.t),
            "p95_daily_peak_capital": round(float(day_max.capital.quantile(0.95))),
            "median_daily_peak_capital": round(float(day_max.capital.median())),
            "days_by_max_open": {int(k): int(v) for k, v in dist.items()},
            "trade_days": int(trading_days),
            "share_days_3plus_open%": round(float((day_max.open >= 3).mean() * 100), 1)}


# ----------------------------------------------------------------------------- 4b. scenarios
def scenarios(t: pd.DataFrame) -> dict:
    """Combined book under the two questions the tests raised: afternoon-momentum option spreads, and
    leaving out the strategies that fail out of sample / on tradability. Strategy rules are unchanged."""
    w = t[(t.date >= COMMON[0]) & (t.date <= COMMON[1])].copy()
    am = w.strategy.eq("Afternoon momentum")
    out = {}
    for name, rs, drop in (
            ("A. All seven, index points (headline)", None, ()),
            ("B. All seven, afternoon at 1% option spread", "opt_1", ()),
            ("C. All seven, afternoon at 3% option spread", "opt_3", ()),
            ("D. Five: without afternoon momentum and BANKNIFTY 1m", None,
             ("Afternoon momentum", "BANKNIFTY 1m cluster")),
            ("E. Four index-option strategies only (NF2C, SXCL, BNCPR, NFTD)", None,
             ("Afternoon momentum", "BANKNIFTY 1m cluster", "VIX straddle"))):
        x = w.copy()
        if rs:
            x.loc[am, "rs"] = x.loc[am, rs]
        x = x[~x.strategy.isin(drop)]
        d = x.groupby("date").rs.sum().reindex(pd.bdate_range(*COMMON), fill_value=0.0)
        mon = d.groupby(d.index.to_period("M")).sum()
        tot = d.to_numpy()
        n = len(tot)
        bdd = np.array([max_dd(tot[RNG.integers(0, n, n)]) for _ in range(3000)])
        out[name] = {"trades": len(x), "trade_PF": round(pf(x.rs), 2), "day_PF": round(pf(d[d != 0]), 2),
                     "net_rs": round(float(x.rs.sum())), "max_dd_rs": round(max_dd(tot)),
                     "mc_dd_p95": round(float(np.percentile(bdd, 5))),
                     "mc_dd_p99": round(float(np.percentile(bdd, 1))),
                     "months_positive%": round(float((mon > 0).mean() * 100), 1),
                     "worst_month": round(float(mon.min())),
                     "net_per_year": round(float(x.rs.sum()) / ((COMMON[1] - COMMON[0]).days / 365.25))}
        d.cumsum().to_pickle(OUT / f"curve_{name[0]}.pkl")
    return out


# ----------------------------------------------------------------------------- 5. together-days
def together_days(daily: pd.DataFrame, k: int = 3) -> dict:
    neg, pos = (daily < 0).sum(axis=1), (daily > 0).sum(axis=1)
    tot = daily.sum(axis=1)
    rows = []
    for d in daily.index[(neg >= k) | (pos >= k)]:
        r = daily.loc[d]
        rows.append({"date": str(d.date()), "losers": int(neg[d]), "winners": int(pos[d]),
                     "lost_by": ", ".join(SHORT[s] for s in ORDER if r[s] < 0),
                     "won_by": ", ".join(SHORT[s] for s in ORDER if r[s] > 0),
                     "loss_rs": round(float(r[r < 0].sum())), "profit_rs": round(float(r[r > 0].sum())),
                     "day_net_rs": round(float(tot[d]))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "together_days.csv", index=False)
    L, W = df[df.losers >= k], df[df.winners >= k]
    by_n = lambda x, col: x.groupby(col).agg(days=("date", "size"), net=("day_net_rs", "sum"),  # noqa: E731
                                              worst=("day_net_rs", "min"), best=("day_net_rs", "max"))
    return {"k": k, "loss_days": len(L), "loss_days_net": round(L.day_net_rs.sum()),
            "loss_days_loss_only": round(L.loss_rs.sum()), "loss_days_profit_same_day": round(L.profit_rs.sum()),
            "loss_days_avg": round(L.day_net_rs.mean()) if len(L) else 0,
            "worst_loss_days": L.nsmallest(15, "day_net_rs").to_dict("records"),
            "loss_by_count": by_n(L, "losers").reset_index().to_dict("records"),
            "win_days": len(W), "win_days_net": round(W.day_net_rs.sum()),
            "win_days_profit_only": round(W.profit_rs.sum()),
            "best_win_days": W.nlargest(10, "day_net_rs").to_dict("records"),
            "win_by_count": by_n(W, "winners").reset_index().to_dict("records"),
            "total_days": len(daily), "active_days": int((daily != 0).any(axis=1).sum()),
            "all_days_net": round(float(tot.sum())),
            "by_year_loss": L.assign(y=L.date.str[:4]).groupby("y").agg(days=("date", "size"),
                                                                           net=("day_net_rs", "sum")
                                                                           ).reset_index().to_dict("records")}


# ----------------------------------------------------------------------------- 6. figures
COL = {"NIFTY 2-candle": "#2a6fdb", "SENSEX cluster": "#e0712c", "BANKNIFTY CPR": "#2e9e5b",
       "BANKNIFTY 1m cluster": "#8a5cc7", "NIFTY trend-day": "#c9405a", "Afternoon momentum": "#1aa3a3",
       "VIX straddle": "#8c7a3a"}


def figures(daily: pd.DataFrame, full_daily: pd.DataFrame, mcp: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    cum = daily.sum(axis=1).cumsum() / 1e5
    peak = cum.cummax()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(cum.index, cum, color="#1f2a44", lw=1.4, label="Combined, 7 strategies")
    a1.set_ylabel("Rs lakh (1 lot each)")
    a1.set_title("Combined equity curve, 2020-10 .. 2026-12 (all seven active)", loc="left")
    a1.legend(loc="upper left", frameon=False)
    a2.fill_between(cum.index, (cum - peak), 0, color="#c9405a", alpha=0.5, lw=0)
    a2.set_ylabel("Drawdown, lakh")
    fig.tight_layout()
    fig.savefig(OUT / "fig_equity_combined.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for s in ORDER:
        c = full_daily[s].cumsum() / 1e5
        ax.plot(c.index, c, color=COL[s], lw=1.1, label=s)
    ax.set_ylabel("Rs lakh (1 lot)")
    ax.set_title("Each strategy, full history of its frozen rules", loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_equity_each.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(np.array(mcp["_dd_samples"]) / 1e5, bins=60, color="#2a6fdb", alpha=0.8)
    ax.axvline(mcp["actual_dd"] / 1e5, color="#c9405a", lw=1.5, label="Backtest max drawdown")
    ax.axvline(mcp["boot_dd_p95"] / 1e5, color="#1f2a44", ls="--", lw=1.2, label="95th percentile")
    ax.axvline(mcp["boot_dd_p99"] / 1e5, color="#1f2a44", ls=":", lw=1.2, label="99th percentile")
    ax.set_xlabel("Maximum drawdown, Rs lakh")
    ax.set_title("Monte Carlo: combined max drawdown, 10,000 day-bootstrap paths", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mc_dd.png", dpi=200)
    plt.close(fig)

    corr = daily.corr()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(7), [SHORT[s] for s in ORDER], rotation=45)
    ax.set_yticks(range(7), [SHORT[s] for s in ORDER])
    ax.grid(False)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Daily P&L correlation, 2020-10 .. 2026-12", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_corr.png", dpi=200)
    plt.close(fig)

    m = daily.sum(axis=1).groupby(daily.index.to_period("M")).sum() / 1e3
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(m.index.to_timestamp(), m, width=20, color=np.where(m >= 0, "#2e9e5b", "#c9405a"))
    ax.set_ylabel("Rs thousand")
    ax.set_title("Combined P&L by month", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_monthly.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    t = pd.read_pickle(OUT / "trades_is.pkl")
    oos = pd.read_pickle(OUT / "trades_oos.pkl")
    t = t[t.strategy.isin(ORDER)]
    full_daily = t.pivot_table(index="date", columns="strategy", values="rs", aggfunc="sum").reindex(
        columns=ORDER).fillna(0.0)
    all_days = pd.bdate_range(full_daily.index.min(), full_daily.index.max())
    full_daily = full_daily.reindex(all_days, fill_value=0.0)
    daily = full_daily.loc[COMMON[0]:COMMON[1]]
    w = t[(t.date >= COMMON[0]) & (t.date <= COMMON[1])]

    res = {"common_window": [str(COMMON[0].date()), str(COMMON[1].date())]}
    res["strategies"] = per_strategy(t, oos)
    res["mc_trades"] = {s: mc_trades(w[w.strategy == s].sort_values("t_in").rs.to_numpy()) for s in ORDER}
    sys.stdout.write("MC per strategy done\n")
    res["mc_portfolio"] = mc_portfolio(daily)
    tot = daily.sum(axis=1)
    mon = tot.groupby(tot.index.to_period("M")).sum()
    yr = tot.groupby(tot.index.year).sum()
    res["combined"] = {"trade_PF": round(pf(w.rs), 2), "day_PF": round(pf(tot[tot != 0]), 2),
                       "trades": len(w), "net_rs": round(float(w.rs.sum())), "max_dd_rs": round(max_dd(tot)),
                       "max_dd_when": str(((tot.cumsum() - tot.cumsum().cummax()).idxmin()).date()),
                       "months": len(mon), "months_positive": int((mon > 0).sum()),
                       "months_positive%": round(float((mon > 0).mean() * 100), 1),
                       "worst_month": [str(mon.idxmin()), round(float(mon.min()))],
                       "best_month": [str(mon.idxmax()), round(float(mon.max()))],
                       "avg_month": round(float(mon.mean())), "median_month": round(float(mon.median())),
                       "years": {int(k): round(float(v)) for k, v in yr.items()},
                       "per_strategy_window": {s: stats(w[w.strategy == s].rs) for s in ORDER},
                       "monthly_positive_by_strategy%": {
                           s: round(float((daily[s].groupby(daily.index.to_period("M")).sum() > 0).mean() * 100),
                                    1) for s in ORDER}}
    mt = daily.groupby(daily.index.to_period("M")).sum()
    mt["TOTAL"] = mt.sum(axis=1)
    mt.round(0).to_csv(OUT / "monthly_by_strategy.csv")
    res["correlation"] = correlation(w, daily)
    res["capital"] = capital(t)
    res["scenarios"] = scenarios(t)
    res["together"] = together_days(daily, 3)
    res["together_full"] = {k: v for k, v in together_days(full_daily, 3).items()
                            if k in ("loss_days", "loss_days_net", "win_days", "win_days_net")}
    together_days(daily, 3)  # rewrite csv for the common window
    figures(daily, full_daily, res["mc_portfolio"])
    res["mc_portfolio"].pop("_dd_samples")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    sys.stdout.write(json.dumps({k: res[k] for k in ("combined", "mc_portfolio", "capital")}, indent=1,
                                default=str)[:6000] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

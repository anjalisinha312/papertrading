"""Markdown reports: daily research note, live status, daily P&L report, monthly dashboard."""
from __future__ import annotations

import csv
from datetime import datetime

from .config import Paths, now_ist, write_json


def _inr(x: float) -> str:
    return f"₹{x:,.0f}"


def _read_csv(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def write_research(paths: Paths, r: dict, uni: dict, plan: dict) -> None:
    reg = r["regime"]
    L = [f"# Market research — {r['date']}", "",
         f"**Regime:** `{reg['label']}` (score {reg['score']:+.2f}) · risk multiplier {plan['risk_multiplier']} · "
         f"intraday bias {plan['intraday_bias']:+.2f}", "",
         f"**Capital plan:** long-term {plan['longterm_fraction']:.0%} · intraday {plan['intraday_fraction']:.0%} "
         f"(MIS margin, {plan['intraday_params'] and 'tuned params below'})", "", "## Summary"]
    L += [f"- {n}" for n in plan.get("notes", [])]
    L += ["", "## Markets", "", "| Instrument | Last | 1D % | 5D % | 1M % |", "|---|---:|---:|---:|---:|"]
    for v in r["quotes"].values():
        L.append(f"| {v['name']} | {v['last']:,} | {v['chg_1d']} | {v['chg_5d']} | {v['chg_1m']} |")
    if r.get("breadth"):
        b = r["breadth"]
        L += ["", "## Breadth (seed universe)", "",
              f"{b['pct_above_50dma']}% above 50-DMA · {b['pct_above_200dma']}% above 200-DMA · "
              f"A/D {b['advances']}/{b['declines']} · {b['near_52w_high']} within 2% of 52-week high"]
    L += ["", "## Sector relative strength vs Nifty", "", "| Sector | RS 1M % | RS 3M % | 5D % | Score |",
          "|---|---:|---:|---:|---:|"]
    for s, v in r["sectors"].items():
        L.append(f"| {s} | {v['rs_1m']} | {v['rs_3m']} | {v['ret_5d']} | {v['score']} |")
    t = plan.get("tuning")
    L += ["", "## Intraday parameters", "", "```", str(plan["intraday_params"]), "```"]
    if t:
        L.append(f"Tuner: adopted={t.get('adopted')} candidate={t.get('candidate')} "
                 f"validation={_brief(t.get('candidate_test'))} current={_brief(t.get('current_test'))} "
                 f"{t.get('reason') or ''}")
    for book in ("intraday", "longterm"):
        ch = uni["changes"][book]
        L += ["", f"## {book.title()} universe ({len(uni[book])})",
              f"Added: {', '.join(ch['added']) or '—'} · Removed: {', '.join(ch['removed']) or '—'}", "",
              "| # | Symbol | Sector | Score | Price | ATR% | 1M % | 6M % | Turnover ₹cr | BSE |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|:-:|"]
        for i, x in enumerate(uni[book], 1):
            L.append(f"| {i} | {x['symbol']} | {x['sector']} | {x['score']} | {x['price']} | {x['atr_pct']} | "
                     f"{x['ret_1m']} | {x['ret_6m']} | {x['turnover_cr']} | {'✓' if x.get('bse') else ''} |")
    if r.get("stock_news"):
        L += ["", "## Stock news flow (last 48h)", "", "| Symbol | Headlines | Sentiment | Top headline |",
              "|---|---:|---:|---|"]
        for s, v in sorted(r["stock_news"].items(), key=lambda kv: -abs(kv[1]["sentiment"]))[:30]:
            L.append(f"| {s} | {v['buzz']} | {v['sentiment']:+.2f} | {v['headlines'][0][:110].replace('|', '/')} |")
    if r.get("headlines"):
        L += ["", "## Market headlines", ""]
        L += [f"- {h['published'][:16]} — {h['title']} ({h['score']:+.1f})" for h in r["headlines"][:15]]
    (paths.research / f"{r['date']}.md").write_text("\n".join(L) + "\n")


def _brief(x) -> str:
    if not x:
        return "n/a"
    return f"₹{x['net']:,.0f}/{x['trades']} trades, win {x['win_rate']:.0%}"


def write_status(paths: Paths, broker, plan: dict, events: list[str], now: datetime) -> dict:
    eq = broker.equity()
    pos = []
    for k, p in broker.positions.items():
        pos.append({"key": k, "book": p["book"], "symbol": p["symbol"], "exchange": p["exchange"], "qty": p["qty"],
                    "avg": round(p["avg"], 2), "mark": round(broker.mark_price(p), 2),
                    "unrealized": round(broker.unrealized(p), 2), "stop": p.get("stop")})
    st = {"time": now.isoformat(timespec="seconds"), "equity": round(eq, 2), "cash": round(broker.cash, 2),
          "pnl_total": round(eq - broker.state["initial_capital"], 2), "regime": plan.get("regime"),
          "positions": pos, "events": events}
    write_json(paths.state / "status.json", st)
    if events:
        with open(paths.journal / "events.log", "a") as f:
            for e in events:
                f.write(f"{now.isoformat(timespec='seconds')} {e}\n")
    return st


def write_daily(paths: Paths, broker, plan: dict, day: str, eod_events: list[str]) -> None:
    trades = [t for t in _read_csv(paths.journal / "trades.csv") if t["exit_ts"].startswith(day)]
    orders = [o for o in _read_csv(paths.journal / "orders.csv") if o["ts"].startswith(day)]
    eqrows = _read_csv(paths.journal / "equity.csv")
    eq = broker.equity()
    prev = float(eqrows[-2]["equity"]) if len(eqrows) >= 2 else broker.state["initial_capital"]
    prev += broker.deposits_on(day) if hasattr(broker, "deposits_on") else 0.0  # new capital is not profit
    by_book = {"intraday": 0.0, "longterm": 0.0}
    for t in trades:
        by_book[t["book"]] += float(t["net_pnl"])
    wins = sum(float(t["net_pnl"]) > 0 for t in trades)
    exch = {"NSE": 0, "BSE": 0}
    for o in orders:
        exch[o["exchange"]] = exch.get(o["exchange"], 0) + 1
    L = [f"# Daily report — {day}", "",
         f"- Equity: **{_inr(eq)}** (day {eq - prev:+,.0f}, since start {eq - broker.state['initial_capital']:+,.0f})",
         f"- Regime: `{plan.get('regime')}` · long-term allocation {plan.get('longterm_fraction', 0):.0%}",
         f"- Realized today: intraday {by_book['intraday']:+,.0f} · long-term {by_book['longterm']:+,.0f} · "
         f"{len(trades)} closed trades, {wins} winners",
         f"- Orders: {len(orders)} (NSE {exch.get('NSE', 0)}, BSE {exch.get('BSE', 0)}) · "
         f"charges paid to date {_inr(broker.state['charges_paid'])}", ""]
    if trades:
        L += ["## Closed trades", "", "| Book | Symbol | Dir | Qty | Entry (ex) | Exit (ex) | Net ₹ | Reason |",
              "|---|---|---|---:|---|---|---:|---|"]
        for t in trades:
            L.append(f"| {t['book']} | {t['symbol']} | {t['direction']} | {t['qty']} | {t['entry_price']} "
                     f"({t['entry_exchange']}) | {t['exit_price']} ({t['exit_exchange']}) | {float(t['net_pnl']):+,.0f} "
                     f"| {t['reason']} |")
    held = broker.book_positions("longterm")
    if held:
        L += ["", "## Long-term holdings", "", "| Symbol | Qty | Avg | Close | Unrealized ₹ | Return % |",
              "|---|---:|---:|---:|---:|---:|"]
        for p in sorted(held.values(), key=lambda p: -broker.unrealized(p)):
            m = broker.mark_price(p)
            L.append(f"| {p['symbol']} | {p['qty']} | {p['avg']:.2f} | {m:.2f} | {broker.unrealized(p):+,.0f} | "
                     f"{100 * (m / p['avg'] - 1):+.2f} |")
    if eod_events:
        L += ["", "## End-of-day actions", ""] + [f"- {e}" for e in eod_events]
    (paths.reports / "daily" / f"{day}.md").write_text("\n".join(L) + "\n")


def write_dashboard(paths: Paths, broker, settings: dict) -> None:
    eqrows = _read_csv(paths.journal / "equity.csv")
    trades = _read_csv(paths.journal / "trades.csv")
    init = broker.state["initial_capital"]
    eq = broker.equity()
    months: dict[str, dict] = {}
    for t in trades:
        m = t["exit_ts"][:7]
        d = months.setdefault(m, {"intraday": 0.0, "longterm": 0.0, "n": 0, "wins": 0, "charges": 0.0})
        d[t["book"]] += float(t["net_pnl"])
        d["n"] += 1
        d["wins"] += float(t["net_pnl"]) > 0
        d["charges"] += float(t["charges"])
    peak, mdd = init, 0.0
    for r in eqrows:
        v = float(r["equity"])
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    month_start = {}
    for r in eqrows:
        month_start.setdefault(r["date"][:7], None)
    prev_eq = init
    month_eq = {}
    for r in eqrows:
        m = r["date"][:7]
        month_eq.setdefault(m, {"start": prev_eq})
        month_eq[m]["end"] = float(r["equity"])
        prev_eq = float(r["equity"])
    L = ["# Paper trading dashboard", "",
         f"_Updated {now_ist().strftime('%Y-%m-%d %H:%M')} IST_", "",
         f"- Starting capital: {_inr(init)} · Equity: **{_inr(eq)}** ({100 * (eq / init - 1):+.2f}%)",
         f"- Max drawdown: {100 * mdd:.2f}% · Total charges: {_inr(broker.state['charges_paid'])}",
         f"- Open positions: {len(broker.positions)}", "",
         "## Monthly results", "", "| Month | Start equity | End equity | Return % | Intraday net ₹ | Long-term realized ₹ | "
         "Trades | Win % |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, e in month_eq.items():
        t = months.get(m, {"intraday": 0, "longterm": 0, "n": 0, "wins": 0})
        L.append(f"| {m} | {e['start']:,.0f} | {e['end']:,.0f} | {100 * (e['end'] / e['start'] - 1):+.2f} | "
                 f"{t['intraday']:+,.0f} | {t['longterm']:+,.0f} | {t['n']} | "
                 f"{(100 * t['wins'] / t['n']) if t['n'] else 0:.0f} |")
    L += ["", "## Equity curve (EOD)", "", "| Date | Equity | Cash | Long-term value | Positions |",
          "|---|---:|---:|---:|---:|"]
    for r in eqrows[-30:]:
        L.append(f"| {r['date']} | {float(r['equity']):,.0f} | {float(r['cash']):,.0f} | "
                 f"{float(r['longterm_value']):,.0f} | {r['open_positions']} |")
    L += ["", "Daily reports: `reports/daily/`, research notes: `research/`, journals: `journal/`."]
    (paths.reports / "DASHBOARD.md").write_text("\n".join(L) + "\n")

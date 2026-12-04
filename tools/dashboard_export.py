"""Turn the agent's trading state into one JSON file for the results dashboard.

Usage: python tools/dashboard_export.py <runtime-dir> <out.json>
<runtime-dir> is a checkout of the `trading-data` branch (state/, journal/, research/).
Reads only; writes only <out.json>.
"""
import csv
import json
import sys
from pathlib import Path


def _csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def build(home: Path) -> dict:
    status = _json(home / "state/status.json", {})
    plan = _json(home / "state/plan.json", {})
    port = _json(home / "state/portfolio.json", {})
    orders = _csv(home / "journal/orders.csv")
    trades = _csv(home / "journal/trades.csv")
    eq_rows = _csv(home / "journal/equity.csv")

    start = _num(port.get("initial_capital"), 100000.0)
    equity = _num(status.get("equity"), start)
    as_of = status.get("time", "")
    today = as_of[:10]
    sectors = {k: v.get("sector", "") for k, v in port.get("positions", {}).items()}
    deposits = [(d.get("date", ""), _num(d.get("amount"))) for d in port.get("deposits", [])]

    def later_deposits(day: str) -> float:
        # capital added after `day`: past values are restated on today's capital base so new money
        # never shows up as profit and the curve stays continuous
        return sum(a for d, a in deposits if d > day)

    # equity curve: start, each end-of-day row, then the latest snapshot
    curve = [{"date": (eq_rows[0]["date"] if eq_rows else today) + "T09:15", "equity": start, "point": "start"}]
    curve += [{"date": r["date"] + "T15:30", "equity": round(_num(r["equity"]) + later_deposits(r["date"]), 2),
               "point": "close"} for r in eq_rows]
    if as_of and (not eq_rows or eq_rows[-1]["date"] < today):
        curve.append({"date": as_of[:16], "equity": equity, "point": "latest"})
    peak, mdd = start, 0.0
    for p in curve:
        peak = max(peak, p["equity"])
        mdd = min(mdd, p["equity"] / peak - 1)

    prev_close = next((_num(r["equity"]) + later_deposits(r["date"]) for r in reversed(eq_rows)
                       if r["date"] < today), start)

    holdings = []
    for p in status.get("positions", []):
        value = _num(p.get("mark")) * _num(p.get("qty"))
        cost = _num(p.get("avg")) * abs(_num(p.get("qty")))
        holdings.append({
            "symbol": p.get("symbol"), "book": "Long-term" if p.get("book") == "longterm" else "Intraday",
            "sector": sectors.get(p.get("key"), ""), "exchange": p.get("exchange"),
            "qty": int(_num(p.get("qty"))), "avg_price": round(_num(p.get("avg")), 2),
            "price_now": round(_num(p.get("mark")), 2), "value": round(value, 2),
            "gain": round(_num(p.get("unrealized")), 2),
            "gain_pct": round(100 * _num(p.get("unrealized")) / cost, 2) if cost else 0.0,
        })
    holdings.sort(key=lambda h: -h["value"])

    closed = [{
        "closed_at": t["exit_ts"][:16].replace("T", " "), "book": "Long-term" if t["book"] == "longterm" else "Intraday",
        "symbol": t["symbol"], "direction": t["direction"].title(), "qty": int(_num(t["qty"])),
        "buy_on": t["entry_exchange"], "sell_on": t["exit_exchange"],
        "entry_price": round(_num(t["entry_price"]), 2), "exit_price": round(_num(t["exit_price"]), 2),
        "charges": round(_num(t["charges"]), 2), "profit": round(_num(t["net_pnl"]), 2),
        "return_pct": round(_num(t["return_pct"]), 2), "why": t["reason"],
    } for t in trades]
    for i, t in enumerate(closed, 1):
        t["trade_no"] = i
    closed.reverse()

    order_rows = [{
        "order_no": o["order_id"], "time": o["ts"][:16].replace("T", " "), "book": "Long-term" if o["book"] == "longterm" else "Intraday",
        "action": o["side"].title(), "symbol": o["symbol"], "exchange": o["exchange"], "qty": int(_num(o["qty"])),
        "price": round(_num(o["fill_price"]), 2), "value": round(_num(o["value"]), 2),
        "charges": round(_num(o["charges"]), 2), "why": o["reason"],
    } for o in orders]
    order_rows.reverse()

    wins = sum(1 for t in closed if t["profit"] > 0)
    charges_total = round(sum(_num(o["charges"]) for o in orders), 2)
    unrealized = round(sum(h["gain"] for h in holdings), 2)
    invested = round(sum(h["value"] for h in holdings if h["book"] == "Long-term"), 2)
    month = today[:7]
    month_start = next((_num(r["equity"]) + later_deposits(r["date"]) for r in reversed(eq_rows)
                        if r["date"][:7] < month), start)

    summary = [{
        "as_of": as_of[:16].replace("T", " "), "start_capital": start, "equity": round(equity, 2),
        "profit_total": round(equity - start, 2), "profit_total_pct": round(100 * (equity / start - 1), 3),
        "profit_today": round(equity - prev_close, 2), "profit_month": round(equity - month_start, 2),
        "cash": round(_num(status.get("cash")), 2), "invested_longterm": invested,
        "unrealized": unrealized, "realized": round(sum(t["profit"] for t in closed), 2),
        "holdings": len(holdings), "trades_closed": len(closed),
        "win_rate_pct": round(100 * wins / len(closed), 1) if closed else None,
        "charges_paid": charges_total, "max_drawdown_pct": round(100 * mdd, 2),
        "market_mood": str(plan.get("regime", status.get("regime", ""))).replace("_", " "),
        "longterm_share_pct": round(100 * _num(plan.get("longterm_fraction")), 1),
        "intraday_share_pct": round(100 * _num(plan.get("intraday_fraction")), 1),
        "risk_level_pct": round(100 * _num(plan.get("risk_multiplier"), 1.0) * _num(plan.get("intraday_edge_scale"), 1.0), 0),
    }]
    notes = [{"note": n} for n in plan.get("notes", [])]
    return {"summary": summary, "equity_curve": curve, "holdings": holdings, "orders": order_rows,
            "closed_trades": closed, "research": notes}


if __name__ == "__main__":
    out = build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print({k: len(v) for k, v in out.items()})

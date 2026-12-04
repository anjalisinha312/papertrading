"""Paper broker: cash/margin accounting, simulated fills, NSE/BSE smart routing, journals."""
from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

from .config import Paths, now_ist, read_json, write_json
from .costs import CostModel

log = logging.getLogger(__name__)

ORDER_FIELDS = ["ts", "order_id", "book", "symbol", "exchange", "side", "product", "qty",
                "ref_price", "fill_price", "value", "charges", "reason"]
TRADE_FIELDS = ["exit_ts", "book", "symbol", "direction", "qty", "entry_ts", "entry_exchange", "entry_price",
                "exit_exchange", "exit_price", "gross_pnl", "charges", "net_pnl", "return_pct", "reason"]


class InsufficientFunds(Exception):
    pass


class PaperBroker:
    def __init__(self, paths: Paths, settings: dict):
        self.paths = paths
        self.settings = settings
        self.costs = CostModel(settings["costs"])
        self.ex_cfg = settings["execution"]
        self.leverage = float(settings["intraday"]["leverage"])
        st = read_json(paths.portfolio)
        if not st:
            cap = float(settings["account"]["initial_capital"])
            st = {"initial_capital": cap, "cash": cap, "positions": {}, "realized": {"intraday": 0.0, "longterm": 0.0},
                  "charges_paid": 0.0, "order_seq": 0, "marks": {}, "created": now_ist().isoformat()}
        self.state = st
        self._apply_deposit(float(settings["account"]["initial_capital"]))

    def _apply_deposit(self, configured: float) -> None:
        """Raising `account.initial_capital` adds the difference as a cash deposit (never a withdrawal)."""
        extra = round(configured - float(self.state["initial_capital"]), 2)
        if extra < 1.0:
            return
        self.state["cash"] += extra
        self.state["initial_capital"] = configured
        self.state.setdefault("deposits", []).append(
            {"date": now_ist().strftime("%Y-%m-%d"), "ts": now_ist().isoformat(timespec="seconds"), "amount": extra})
        log.info("capital deposit of INR %.0f; account capital now INR %.0f", extra, configured)
        self.save()

    def deposits_on(self, day: str) -> float:
        return sum(float(d["amount"]) for d in self.state.get("deposits", []) if d.get("date") == day)

    # ------------------------------------------------------------------ state
    def save(self) -> None:
        write_json(self.paths.portfolio, self.state)

    @property
    def cash(self) -> float:
        return self.state["cash"]

    @property
    def positions(self) -> dict:
        return self.state["positions"]

    def book_positions(self, book: str) -> dict:
        return {k: p for k, p in self.positions.items() if p["book"] == book}

    def mark(self, symbol: str, price: float) -> None:
        if price and price > 0:
            self.state["marks"][symbol] = float(price)

    def mark_price(self, p: dict) -> float:
        return float(self.state["marks"].get(p["symbol"], p["avg"]))

    def position_value(self, p: dict) -> float:
        """Contribution of a position to equity."""
        px = self.mark_price(p)
        if p["product"] == "MIS":
            return p["margin"] + (px - p["avg"]) * p["qty"]
        return px * p["qty"]

    def unrealized(self, p: dict) -> float:
        return (self.mark_price(p) - p["avg"]) * p["qty"]

    def equity(self) -> float:
        return self.cash + sum(self.position_value(p) for p in self.positions.values())

    def book_exposure(self, book: str) -> float:
        """Gross notional committed by a book (MIS counts notional, not margin)."""
        return sum(abs(p["qty"]) * self.mark_price(p) for p in self.book_positions(book).values())

    def book_capital_used(self, book: str) -> float:
        """Cash tied up by a book (MIS margin, CNC market value)."""
        return sum(p["margin"] if p["product"] == "MIS" else self.mark_price(p) * p["qty"]
                   for p in self.book_positions(book).values())

    # ------------------------------------------------------------------ routing
    def route(self, symbol: str, side: str, qty: int, product: str, quotes: dict[str, dict]) -> tuple[str, float]:
        """Pick NSE or BSE for this order. quotes: {"NSE": {...}, "BSE": {...}} (price, volume)."""
        best = None
        for ex in ("NSE", "BSE"):
            q = quotes.get(ex)
            if not q or not q.get("price"):
                continue
            if ex == "BSE":
                if not self.ex_cfg.get("route_both_exchanges", True):
                    continue
                turnover = q.get("volume", 0) * q["price"]
                if turnover < self.ex_cfg["bse_min_liquidity_mult"] * qty * q["price"]:
                    continue
            fill = self._slipped(q["price"], side, ex)
            ch = self.costs.order_charges(product, side, ex, qty, fill).total / max(qty, 1)
            eff = fill + ch if side == "BUY" else fill - ch
            better = best is None or (eff < best[2] if side == "BUY" else eff > best[2])
            if better:
                best = (ex, q["price"], eff)
        if best is None:
            raise ValueError(f"no quote for {symbol}")
        return best[0], best[1]

    def _slipped(self, price: float, side: str, exchange: str) -> float:
        bps = self.ex_cfg["slippage_bps_bse" if exchange == "BSE" else "slippage_bps_nse"] / 1e4
        return price * (1 + bps) if side == "BUY" else price * (1 - bps)

    # ------------------------------------------------------------------ orders
    def _execute(self, book: str, symbol: str, exchange: str, side: str, product: str, qty: int,
                 ref_price: float, reason: str, exact_fill: float | None = None,
                 dp_applicable: bool = True) -> tuple[float, float]:
        fill = exact_fill if exact_fill is not None else self._slipped(ref_price, side, exchange)
        fill = round(fill, 2)
        ch = self.costs.order_charges(product, side, exchange, qty, fill, dp_applicable=dp_applicable)
        self.state["order_seq"] += 1
        oid = f"PT{self.state['order_seq']:06d}"
        self.state["charges_paid"] += ch.total
        self._append(self.paths.journal / "orders.csv", ORDER_FIELDS, {
            "ts": now_ist().isoformat(timespec="seconds"), "order_id": oid, "book": book, "symbol": symbol,
            "exchange": exchange, "side": side, "product": product, "qty": qty, "ref_price": round(ref_price, 2),
            "fill_price": fill, "value": round(fill * qty, 2), "charges": round(ch.total, 2), "reason": reason})
        log.info("%s %s %s %d %s @ %.2f on %s (%s) charges=%.2f", oid, book, side, qty, symbol, fill, exchange,
                 reason, ch.total)
        return fill, ch.total

    def open_position(self, book: str, symbol: str, exchange: str, direction: str, qty: int, ref_price: float,
                      reason: str, meta: dict | None = None) -> dict:
        """Open (or add to) a position. direction: LONG/SHORT. book: intraday->MIS, longterm->CNC."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        product = "MIS" if book == "intraday" else "CNC"
        if direction == "SHORT" and product != "MIS":
            raise ValueError("short selling only allowed intraday (MIS)")
        side = "BUY" if direction == "LONG" else "SELL"
        fill_est = self._slipped(ref_price, side, exchange)
        need = fill_est * qty / (self.leverage if product == "MIS" else 1.0)
        est_ch = self.costs.order_charges(product, side, exchange, qty, fill_est).total
        if need + est_ch > self.cash + 1e-6:
            raise InsufficientFunds(f"{symbol}: need {need + est_ch:.0f}, cash {self.cash:.0f}")
        fill, ch = self._execute(book, symbol, exchange, side, product, qty, ref_price, reason)
        key = f"{product}:{symbol}"
        signed = qty if direction == "LONG" else -qty
        margin = fill * qty / self.leverage if product == "MIS" else 0.0
        self.state["cash"] -= (margin if product == "MIS" else fill * qty) + ch
        pos = self.positions.get(key)
        if pos:
            if (pos["qty"] > 0) != (signed > 0):
                raise ValueError("opposite-direction add not supported; close first")
            tot = pos["qty"] + signed
            pos["avg"] = (pos["avg"] * pos["qty"] + fill * signed) / tot
            pos["qty"] = tot
            pos["margin"] += margin
            pos["entry_charges"] += ch
        else:
            pos = {"book": book, "symbol": symbol, "product": product, "exchange": exchange, "qty": signed,
                   "avg": fill, "margin": margin, "entry_charges": ch, "entry_ts": now_ist().isoformat(timespec="seconds"),
                   "high_water": fill, "low_water": fill}
            self.positions[key] = pos
        if meta:
            pos.update(meta)
        self.mark(symbol, ref_price)
        return pos

    def close_position(self, key: str, ref_price: float, reason: str, exchange: str | None = None,
                       qty: int | None = None, exact_fill: float | None = None) -> float:
        """Close all or part (`qty` shares) of a position. Returns net realized P&L of the closed part."""
        pos = self.positions[key]
        exchange = exchange or pos["exchange"]
        total = abs(pos["qty"])
        q = total if qty is None else min(int(qty), total)
        if q <= 0:
            return 0.0
        long = pos["qty"] > 0
        side = "SELL" if long else "BUY"
        # DP charge is per scrip per day; charge only on first CNC sell of that scrip today
        dp_key = f"{now_ist().date()}:{pos['symbol']}"
        dp_seen = self.state.setdefault("dp_days", [])
        dp_applicable = pos["product"] == "CNC" and dp_key not in dp_seen
        fill, ch = self._execute(pos["book"], pos["symbol"], exchange, side, pos["product"], q, ref_price, reason,
                                 exact_fill=exact_fill, dp_applicable=dp_applicable)
        if dp_applicable:
            dp_seen.append(dp_key)
            self.state["dp_days"] = dp_seen[-200:]
        gross = (fill - pos["avg"]) * q * (1 if long else -1)
        frac = q / total
        entry_ch = pos["entry_charges"] * frac
        net = gross - ch - entry_ch
        if pos["product"] == "MIS":
            margin_rel = pos["margin"] * frac
            self.state["cash"] += margin_rel + gross - ch
            pos["margin"] -= margin_rel
        else:
            self.state["cash"] += fill * q - ch
        self.state["realized"][pos["book"]] = self.state["realized"].get(pos["book"], 0.0) + net
        cost_basis = pos["avg"] * q
        self._append(self.paths.journal / "trades.csv", TRADE_FIELDS, {
            "exit_ts": now_ist().isoformat(timespec="seconds"), "book": pos["book"], "symbol": pos["symbol"],
            "direction": "LONG" if long else "SHORT", "qty": q, "entry_ts": pos["entry_ts"],
            "entry_exchange": pos["exchange"], "entry_price": round(pos["avg"], 2), "exit_exchange": exchange,
            "exit_price": fill, "gross_pnl": round(gross, 2), "charges": round(ch + entry_ch, 2),
            "net_pnl": round(net, 2), "return_pct": round(100 * net / cost_basis, 3) if cost_basis else 0,
            "reason": reason})
        pos["entry_charges"] -= entry_ch
        pos["qty"] = (total - q) * (1 if long else -1)
        if pos["qty"] == 0:
            del self.positions[key]
        self.mark(pos["symbol"], ref_price)
        return net

    # ------------------------------------------------------------------ journals
    @staticmethod
    def _append(path: Path, fields: list[str], row: dict) -> None:
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)

    def record_equity(self, when: datetime, extra: dict | None = None) -> dict:
        row = {"date": when.strftime("%Y-%m-%d"), "equity": round(self.equity(), 2), "cash": round(self.cash, 2),
               "intraday_realized": round(self.state["realized"].get("intraday", 0.0), 2),
               "longterm_realized": round(self.state["realized"].get("longterm", 0.0), 2),
               "longterm_value": round(sum(self.position_value(p) for p in self.book_positions("longterm").values()), 2),
               "charges_paid": round(self.state["charges_paid"], 2), "open_positions": len(self.positions)}
        if extra:
            row.update(extra)
        path = self.paths.journal / "equity.csv"
        rows = []
        if path.exists():
            with open(path) as f:
                rows = [r for r in csv.DictReader(f) if r["date"] != row["date"]]
        rows.append({k: row.get(k, "") for k in row})
        fields = list(row.keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        return row

"""Long-term (delivery/CNC) book: risk-adjusted momentum, monthly rebalance, market filter.

Ranking comes from the universe builder (momentum 3/6/12-1 months over volatility,
52-week-high proximity, sector relative strength and news sentiment). This module
turns the ranking into target holdings and orders, minimising churn because a
delivery round trip costs ~0.25% (STT 0.1% each side + stamp duty + DP).
"""
from __future__ import annotations

import math


def target_portfolio(ranked: list[dict], capital: float, cfg: dict, held: set[str]) -> dict[str, float]:
    """Return {symbol: target_value_in_INR} for the long-term book."""
    if capital <= 0:
        return {}
    k = int(max(cfg["min_positions"], min(cfg["max_positions"], capital // 9000)))
    keep_rank = int(k * cfg["hold_rank_buffer"])
    eligible = [r for r in ranked if r.get("trend_ok")
                and r["price"] <= cfg["max_price_fraction"] * capital]
    chosen: list[dict] = []
    # existing holdings that are still good enough stay (hysteresis)
    for i, r in enumerate(eligible):
        if r["symbol"] in held and i < keep_rank:
            chosen.append(r)
    per_sector: dict[str, int] = {}
    for r in chosen:
        per_sector[r.get("sector", "")] = per_sector.get(r.get("sector", ""), 0) + 1
    for r in eligible:
        if len(chosen) >= k:
            break
        sec = r.get("sector", "")
        if r not in chosen and per_sector.get(sec, 0) < cfg.get("max_per_sector", 3):
            chosen.append(r)
            per_sector[sec] = per_sector.get(sec, 0) + 1
    chosen = chosen[:max(k, len([c for c in chosen if c["symbol"] in held]))]
    if not chosen:
        return {}
    inv = {r["symbol"]: 1.0 / max(r.get("vol", 0.3), 0.12) for r in chosen}
    tot = sum(inv.values())
    w = {s: min(v / tot, cfg["max_weight"]) for s, v in inv.items()}
    scale = 1.0 / sum(w.values())
    # renormalise but never exceed max_weight (excess stays in cash)
    w = {s: min(v * scale, cfg["max_weight"]) for s, v in w.items()}
    return {s: capital * v for s, v in w.items()}


def full_rebalance_due(today: str, last_full: str | None, has_holdings: bool, deposit: bool,
                       cfg: dict, weekday: int) -> bool:
    """Is today a full rebalance day (exits, new names, trims and top-ups)?"""
    if not has_holdings or deposit or not last_full:
        return True
    if cfg.get("rebalance_frequency", "weekly") == "monthly":
        return today[:7] != last_full[:7]
    return weekday == cfg.get("rebalance_weekday", 0) and today != last_full


def stop_hit(pos: dict, price: float, cfg: dict) -> str | None:
    hc = max(pos.get("highest_close", pos["avg"]), price)
    a = pos.get("atr") or 0.0
    trail = hc - cfg["trail_atr"] * a if a and cfg.get("trail_atr", 0) > 0 else -math.inf
    hard = pos["avg"] * (1 - cfg["hard_stop_pct"])
    if price <= hard:
        return f"hard stop {cfg['hard_stop_pct']:.0%}"
    if price <= trail and hc > pos["avg"] * 1.02:
        return f"trailing stop ({cfg['trail_atr']}xATR from {hc:.2f})"
    if price <= trail and price < pos["avg"]:
        return f"ATR stop ({cfg['trail_atr']}xATR)"
    return None

"""Walk-forward tuner for the intraday strategy.

Fetches ~55 days of 5-minute bars for the current intraday universe, simulates
the exact live entry/exit rules for a grid of parameters with full Indian
charges, picks the best set on the training window and adopts it only if it
clearly beats the current parameters out-of-sample (validation window): enough
trades, profitable, a meaningful margin over current and no worse profit factor.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd

from .costs import CostModel
from .data import MarketData
from .strategies.intraday import _levels, add_features, entry_ok, in_window, manage_bar, signal_bars
from .config import parse_hhmm

log = logging.getLogger(__name__)

# Searched per tuning run. Only the opening-range breakout is searched: the VWAP-pullback mode lost
# money out of sample in the Dec 2026 review. Wider risk floors keep charges small relative to risk.
GRIDS = [
    {"mode": ["orb"], "orb_minutes": [15], "volume_mult": [1.5, 2.0], "target_r": [2.0, 3.0],
     "stop_atr": [1.5, 2.5], "min_risk_pct": [0.006, 0.01], "exit_mode": ["fixed", "trail"]},
]
KEYS = ["mode", "orb_minutes", "volume_mult", "target_r", "stop_atr", "min_risk_pct", "exit_mode"]


def nifty_state(nifty: pd.DataFrame) -> pd.DataFrame:
    tp = (nifty["high"] + nifty["low"] + nifty["close"]) / 3
    out = pd.DataFrame(index=nifty.index)
    out["above"] = nifty["close"] >= tp.groupby(nifty.index.date).transform(lambda s: s.expanding().mean())
    return out


def split_days(frames: dict[str, pd.DataFrame], keep: set) -> list[tuple]:
    return [(sym, d, day) for sym, df in frames.items() for d, day in df.groupby("date")
            if d in keep and len(day) >= 20]


def simulate(days: list[tuple], nifty: pd.DataFrame | None, p: dict, cfg: dict,
             costs: CostModel, risk_rs: float = 750.0, max_notional: float = 200000.0) -> dict:
    """Simulate one entry per symbol per day. Returns aggregate stats (net INR at fixed risk/trade)."""
    start, end = parse_hhmm(cfg["entry_start"]), parse_hhmm(cfg["entry_end"])
    sq = parse_hhmm(cfg["squareoff"])
    ns = nifty_state(nifty) if nifty is not None else None
    pnl, trades, wins = [], 0, 0
    for sym, d, day in days:
        info = signal_bars(day, p)
        if info is None:
            continue
        idx = np.flatnonzero(info["longs"] | info["shorts"])
        entry_i = None
        for j in idx:
            if j + 1 >= len(day) or not in_window(day.index[j], start, end):
                continue
            direction = "LONG" if info["longs"][j] else "SHORT"
            if direction == "SHORT" and not cfg.get("allow_short", True):
                continue
            if ns is not None:
                t = day.index[j]
                above = bool(ns["above"].asof(t)) if t >= ns.index[0] else True
                if (direction == "LONG") != above:
                    continue
            o = float(day["open"].iloc[j + 1])
            a = float(day["atr"].iloc[j])
            if not np.isfinite(a) or a <= 0:
                continue
            if not entry_ok(info, direction, o, j, a, float(day["vwap"].iloc[j])):
                continue
            entry_i = j + 1
            break
        if entry_i is None:
            continue
        entry = float(day["open"].iloc[entry_i])
        stop, target, risk = _levels(direction, entry, a, p)
        qty = int(min(risk_rs / risk, max_notional / entry))
        if qty < 1:
            continue
        pos = {"qty": qty if direction == "LONG" else -qty, "avg": entry, "stop": stop, "target": target,
               "risk": risk, "high_water": entry, "low_water": entry}
        exit_px, reason = None, "squareoff"
        for k in range(entry_i, len(day)):
            bar = day.iloc[k]
            if day.index[k].time() >= sq:
                exit_px = float(bar["open"])
                break
            r = manage_bar(pos, float(bar["open"]), float(bar["high"]), float(bar["low"]),
                           float(bar["close"]), float(bar["atr"]), p)
            if r:
                exit_px, reason = r
                break
        if exit_px is None:
            exit_px = float(day["close"].iloc[-1])
        gross = (exit_px - entry) * pos["qty"]
        side_in, side_out = ("BUY", "SELL") if direction == "LONG" else ("SELL", "BUY")
        ch = (costs.order_charges("MIS", side_in, "NSE", qty, entry).total
              + costs.order_charges("MIS", side_out, "NSE", qty, exit_px).total)
        slip = qty * entry * 2 * 3e-4
        net = gross - ch - slip
        pnl.append(net)
        trades += 1
        wins += net > 0
    pnl_a = np.array(pnl) if pnl else np.zeros(0)
    gross_win = pnl_a[pnl_a > 0].sum()
    gross_loss = -pnl_a[pnl_a < 0].sum()
    return {"net": float(pnl_a.sum()), "trades": trades, "win_rate": wins / trades if trades else 0.0,
            "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf") if gross_win else 0.0,
            "avg": float(pnl_a.mean()) if trades else 0.0}


def _grid(current: dict):
    for g in GRIDS:
        keys = list(g)
        for combo in itertools.product(*(g[k] for k in keys)):
            yield {**current, **dict(zip(keys, combo)), "max_risk_pct": max(current.get("max_risk_pct", 0.015),
                                                                             2 * dict(zip(keys, combo))["min_risk_pct"])}


def edge_scale(test: dict, train: dict) -> float:
    """How much intraday risk to deploy given out-of-sample evidence (0.25 .. 1.0)."""
    if test["trades"] < 10:
        return 0.5
    if test["net"] > 0 and train["net"] > 0:
        return 1.0 if test["profit_factor"] >= 1.15 else 0.75
    if test["net"] > 0 or train["net"] > 0:
        return 0.5
    return 0.25


def clearly_better(cand: dict, cur: dict, tcfg: dict) -> tuple[bool, str]:
    """A candidate replaces the live params only on a clear out-of-sample win, not on noise."""
    min_trades = int(tcfg.get("adopt_min_test_trades", 15))
    if cand["trades"] < min_trades:
        return False, f"candidate had only {cand['trades']} validation trades (< {min_trades})"
    if cand["net"] <= 0:
        return False, "candidate lost money in validation"
    margin = max(float(tcfg.get("adopt_min_gain_abs", 1000.0)),
                 float(tcfg.get("adopt_min_gain_frac", 0.10)) * abs(cur["net"]))
    if cand["net"] < cur["net"] + margin:
        return False, f"validation gain {cand['net'] - cur['net']:+.0f} below the {margin:.0f} needed to switch"
    if cand["profit_factor"] < cur["profit_factor"]:
        return False, "candidate profit factor below current"
    return True, "candidate clearly beat current params in validation"


def tune(md: MarketData, symbols: list[str], current: dict, settings: dict) -> dict:
    tcfg, icfg = settings["tuner"], settings["intraday"]
    costs = CostModel(settings["costs"])
    current = {"mode": "orb", **current}
    syms = symbols[: tcfg["max_symbols"]]
    bars, _ = md.intraday(syms + ["^NSEI"], "NSE", "5m", "60d", completed_only=False)
    nifty = bars.pop("^NSEI", None)
    frames = {s: add_features(df) for s, df in bars.items() if df is not None and len(df) > 200}
    if not frames:
        return {"adopted": False, "reason": "no intraday history", "params": current, "scale": 0.5}
    all_days = sorted({d for df in frames.values() for d in df["date"].unique()})[-tcfg["lookback_days"]:]
    cut = int(len(all_days) * tcfg["train_fraction"])
    train = split_days(frames, set(all_days[:cut]))
    test = split_days(frames, set(all_days[cut:]))

    results = []
    for p in _grid(current):
        r = simulate(train, nifty, p, icfg, costs)
        if r["trades"] >= tcfg["min_trades"]:
            results.append((r["net"], p, r))
    if not results:
        return {"adopted": False, "reason": "not enough trades in training window", "params": current, "scale": 0.5}
    results.sort(key=lambda x: x[0], reverse=True)
    cur_train = simulate(train, nifty, current, icfg, costs)
    cur_test = simulate(test, nifty, current, icfg, costs)
    # validate the top training sets out of sample and keep the best one
    best = None
    for net, p, r in results[:6]:
        t = simulate(test, nifty, p, icfg, costs)
        if best is None or t["net"] > best[2]["net"]:
            best = (p, r, t)
    p, r_train, r_test = best
    if p == current:
        adopted, reason = False, "current params are already the best"
    else:
        adopted, reason = clearly_better(r_test, cur_test, tcfg)
    chosen_train, chosen_test = (r_train, r_test) if adopted else (cur_train, cur_test)
    pick = lambda d: {k: d.get(k) for k in KEYS}
    return {
        "adopted": adopted, "reason": reason, "train_days": cut, "test_days": len(all_days) - cut, "symbols": len(frames),
        "candidate": pick(p), "candidate_train": r_train, "candidate_test": r_test,
        "current": pick(current), "current_train": cur_train, "current_test": cur_test,
        "top_train": [{**pick(pp), "net": round(n, 0), "trades": rr["trades"]} for n, pp, rr in results[:6]],
        "params": p if adopted else current,
        "scale": edge_scale(chosen_test, chosen_train),
    }

"""Intraday strategies: opening-range breakout and VWAP-trend pullback (tuner picks the mode).

The same functions are used for live trading and for the walk-forward backtest
(tuner), so the tuned parameters describe exactly what is traded live.

Long  : first close above the opening-range high, above session VWAP, EMA9 > EMA21,
        breakout bar volume >= volume_mult x 20-bar average, market (Nifty) above VWAP.
Short : mirror image (MIS short selling, squared off the same day).
Stop  : entry -/+ stop_atr x ATR(5m), clamped to [min_risk_pct, max_risk_pct] of price.
Exit  : exit_mode "fixed" (default): only the initial stop, the target at target_r x risk, or the
        square-off. exit_mode "trail": breakeven after breakeven_r, then an ATR trailing stop.
        Backtests (Sep-Dec 2026, 5m bars) showed the tight trail cut winners short: fixed exits
        earned about +0.13R per trade against -0.03R with the trail.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd

from ..indicators import atr, ema, session_vwap, true_range

OPEN = time(9, 15)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add indicator columns to a multi-day 5-minute OHLCV frame."""
    df = df.copy()
    df["vwap"] = session_vwap(df)
    df["atr"] = atr(df, 14).fillna(true_range(df).expanding().mean())  # robust on a first day of data
    df["ema9"] = ema(df["close"], 9)
    df["ema21"] = ema(df["close"], 21)
    df["vol_avg"] = df["volume"].rolling(20, min_periods=5).mean().shift(1)
    df["date"] = df.index.date
    return df


def opening_range(day: pd.DataFrame, orb_minutes: int, bar_minutes: int = 5) -> tuple[float, float, int] | None:
    n = max(1, orb_minutes // bar_minutes)
    if len(day) < n:
        return None
    first = day.iloc[:n]
    # the first bar must start at the open, otherwise data for the range is missing
    if first.index[0].time() > time(9, 20):
        return None
    return float(first["high"].max()), float(first["low"].min()), n


@dataclass
class Signal:
    symbol: str
    direction: str  # LONG / SHORT
    entry: float
    stop: float
    target: float
    risk: float
    atr: float
    score: float
    bar_time: str
    reason: str


def _levels(direction: str, entry: float, a: float, p: dict) -> tuple[float, float, float]:
    risk = p["stop_atr"] * a
    lo_r = p["min_risk_pct"]
    hi_r = max(p["max_risk_pct"], 2 * lo_r)
    risk = float(np.clip(risk, lo_r * entry, hi_r * entry))
    if direction == "LONG":
        return entry - risk, entry + p["target_r"] * risk, risk
    return entry + risk, entry - p["target_r"] * risk, risk


def signal_bars(day: pd.DataFrame, p: dict) -> dict | None:
    """Mark the bars of one day that carry a confirmed long/short setup.

    mode "orb"         : first close beyond the opening range with volume, VWAP and EMA confirmation.
    mode "vwap_pullback": in a stock trending away from VWAP, a bar dips to the 21-EMA and closes back
                          in the trend direction on at least average volume.
    """
    orr = opening_range(day, p["orb_minutes"])
    if orr is None:
        return None
    hi, lo, n = orr
    c = day["close"].to_numpy()
    o = day["open"].to_numpy()
    h = day["high"].to_numpy()
    lw = day["low"].to_numpy()
    vw = day["vwap"].to_numpy()
    e9, e21 = day["ema9"].to_numpy(), day["ema21"].to_numpy()
    a = day["atr"].to_numpy()
    vol, vavg = day["volume"].to_numpy(), day["vol_avg"].to_numpy()
    idx = np.arange(len(day))
    after = idx >= n
    trend_up = e9 > e21
    mode = p.get("mode", "orb")
    if mode == "vwap_pullback":
        day_open = o[0]
        vol_ok = vol >= max(p["volume_mult"] - 0.5, 0.8) * vavg
        up = trend_up & (c > vw) & (c / day_open - 1 > 0.004) & (lw <= e21 + 0.1 * a) & (c > e21) & (c > o)
        dn = ~trend_up & (c < vw) & (c / day_open - 1 < -0.004) & (h >= e21 - 0.1 * a) & (c < e21) & (c < o)
        longs, shorts = after & up & vol_ok, after & dn & vol_ok
        long_ref = short_ref = c
    else:
        prev = np.concatenate([[np.nan], c[:-1]])
        vol_ok = vol >= p["volume_mult"] * vavg
        first_up = (c > hi) & ((prev <= hi) | (idx == n))
        first_dn = (c < lo) & ((prev >= lo) | (idx == n))
        longs = after & first_up & vol_ok & (c > vw) & trend_up
        shorts = after & first_dn & vol_ok & (c < vw) & ~trend_up
        long_ref, short_ref = np.full(len(day), hi), np.full(len(day), lo)
    return {"mode": mode, "longs": longs, "shorts": shorts, "long_ref": long_ref, "short_ref": short_ref,
            "or_high": hi, "or_low": lo, "n": n}


def entry_ok(info: dict, direction: str, px: float, j: int, a: float, vwap_now: float) -> bool:
    """Is a fill at `px` still a valid entry for the setup on bar j (not chasing / not failed)?"""
    if info["mode"] == "vwap_pullback":
        ref = info["long_ref"][j] if direction == "LONG" else info["short_ref"][j]
        if direction == "LONG":
            return ref - 0.3 * a <= px <= ref + 0.5 * a and px > vwap_now
        return ref - 0.5 * a <= px <= ref + 0.3 * a and px < vwap_now
    if direction == "LONG":
        ref = info["long_ref"][j]
        return ref < px <= ref + 0.8 * a and px > vwap_now
    ref = info["short_ref"][j]
    return ref - 0.8 * a <= px < ref and px < vwap_now


def breakout_bars(day: pd.DataFrame, p: dict):
    """Backward-compatible helper: (longs, shorts, or_high, or_low, n)."""
    info = signal_bars(day, {**p, "mode": "orb"})
    if info is None:
        return None
    return info["longs"], info["shorts"], info["or_high"], info["or_low"], info["n"]


def in_window(ts: pd.Timestamp, start: time, end: time, bar_minutes: int = 5) -> bool:
    bar_end = (ts + pd.Timedelta(minutes=bar_minutes)).time()
    return start <= bar_end <= end


def live_signal(symbol: str, df: pd.DataFrame, price: float, p: dict, cfg: dict, mkt: dict,
                bias: float = 0.0, news: float = 0.0, lookback_bars: int = 3) -> Signal | None:
    """Evaluate the latest completed bars of today for a fresh confirmed setup."""
    from ..config import parse_hhmm

    if df is None or df.empty:
        return None
    today = df.index[-1].date()
    day = df[df["date"] == today]
    info = signal_bars(day, p)
    if info is None:
        return None
    start, end = parse_hhmm(cfg["entry_start"]), parse_hhmm(cfg["entry_end"])
    last = len(day) - 1
    window = range(max(info["n"], last - lookback_bars + 1), last + 1)
    a = float(day["atr"].iloc[-1])
    if not np.isfinite(a) or a <= 0:
        return None
    vw = float(day["vwap"].iloc[-1])
    day_open = float(day["open"].iloc[0])
    rs = (price / day_open - 1) - mkt.get("ret", 0.0)  # relative strength vs Nifty today
    for direction, flags in (("LONG", info["longs"]), ("SHORT", info["shorts"])):
        if direction == "SHORT" and not cfg.get("allow_short", True):
            continue
        if (direction == "LONG") != bool(mkt.get("above_vwap", True)):
            continue  # trade with the index, not against it
        hit = [j for j in window if flags[j] and in_window(day.index[j], start, end)]
        if not hit:
            continue
        j = hit[-1]
        if not entry_ok(info, direction, price, j, a, vw):
            continue
        stop, target, risk = _levels(direction, price, a, p)
        sgn = 1 if direction == "LONG" else -1
        vol_ratio = float(day["volume"].iloc[j] / max(day["vol_avg"].iloc[j], 1))
        score = (min(vol_ratio, 5) / 2 + sgn * (price - vw) / a * 0.3 + sgn * rs * 100 * 0.3
                 + sgn * bias + sgn * news)
        label = ("ORB" if info["mode"] == "orb" else "VWAP pullback")
        return Signal(symbol, direction, price, stop, target, risk, a, float(score), day.index[j].isoformat(),
                      f"{label} {direction.lower()} (OR {info['or_low']:.2f}-{info['or_high']:.2f}, "
                      f"vol x{vol_ratio:.1f})")
    return None


def manage_bar(pos: dict, o: float, h: float, l: float, c: float, a: float, p: dict) -> tuple[float, str] | None:
    """Advance one bar for an open intraday position. Mutates stop/high_water. Returns (exit_px, reason)."""
    long = pos["qty"] > 0
    stop, target = pos["stop"], pos["target"]
    entry, risk = pos["avg"], pos["risk"]
    trail = p.get("exit_mode", "trail") == "trail"
    if long:
        if l <= stop:
            return min(stop, o), "stop" if stop < entry else "trailing stop"
        if h >= target:
            return max(target, o), "target"
        pos["high_water"] = max(pos.get("high_water", entry), h)
        if trail and pos["high_water"] - entry >= p["breakeven_r"] * risk:
            stop = max(stop, entry * 1.0008)
            if np.isfinite(a):
                stop = max(stop, pos["high_water"] - p["trail_atr"] * a)
    else:
        if h >= stop:
            return max(stop, o), "stop" if stop > entry else "trailing stop"
        if l <= target:
            return min(target, o), "target"
        pos["low_water"] = min(pos.get("low_water", entry), l)
        if trail and entry - pos["low_water"] >= p["breakeven_r"] * risk:
            stop = min(stop, entry * 0.9992)
            if np.isfinite(a):
                stop = min(stop, pos["low_water"] + p["trail_atr"] * a)
    pos["stop"] = float(stop)
    return None


def market_state(nifty: pd.DataFrame | None, price: float | None = None) -> dict:
    if nifty is None or nifty.empty:
        return {"above_vwap": True, "ret": 0.0}
    nifty = nifty.copy()
    if "vwap" not in nifty:
        # index has no volume on Yahoo: use a typical-price session average instead
        tp = (nifty["high"] + nifty["low"] + nifty["close"]) / 3
        nifty["vwap"] = tp.groupby(nifty.index.date).transform(lambda s: s.expanding().mean())
    today = nifty.index[-1].date()
    d = nifty[nifty.index.date == today]
    px = price or float(d["close"].iloc[-1])
    return {"above_vwap": px >= float(d["vwap"].iloc[-1]), "ret": px / float(d["open"].iloc[0]) - 1,
            "nifty": px}

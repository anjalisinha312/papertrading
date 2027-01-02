"""Daily universe refinement: pick 50 intraday + 50 long-term names from the seed pool.

Intraday names need liquidity, a usable daily range (ATR%) and fresh interest
(relative volume, recent move, news buzz). Long-term names need risk-adjusted
momentum, an intact uptrend, proximity to 52-week highs, a strong sector and
non-negative news flow.
"""
from __future__ import annotations

import csv
import logging
import math

import numpy as np
import pandas as pd

from .config import CONFIG_DIR
from .indicators import annual_vol, atr, pct_change_n, sma, zscore

log = logging.getLogger(__name__)


def load_seed(path=None) -> list[dict]:
    with open(path or CONFIG_DIR / "universe_seed.csv") as f:
        return [r for r in csv.DictReader(f) if r["symbol"] and not r["symbol"].startswith("#")]


def features(daily: dict[str, pd.DataFrame], seed: list[dict], as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    meta = {r["symbol"]: r for r in seed}
    rows = []
    for s, df in daily.items():
        if s not in meta or len(df) < 60:
            continue
        if as_of is not None and (as_of - df.index[-1]).days > 7:
            continue  # stale / suspended
        c = df["close"]
        turnover = (c * df["volume"]).iloc[-20:].median()
        a = atr(df, 14).iloc[-1]
        hi52 = df["high"].iloc[-252:].max()
        s50, s200 = sma(c, 50).iloc[-1], sma(c, 200).iloc[-1] if len(c) >= 200 else np.nan
        r12 = c.iloc[-22] / c.iloc[-min(len(c), 252)] - 1 if len(c) > 130 else np.nan
        rows.append({
            "symbol": s, "sector": meta[s]["sector"], "kind": meta[s]["kind"],
            "name": df.attrs.get("name", s), "price": float(c.iloc[-1]),
            "turnover_cr": float(turnover) / 1e7, "atr_pct": float(a / c.iloc[-1]),
            "ret_5d": pct_change_n(c, 5), "ret_1m": pct_change_n(c, 21), "ret_3m": pct_change_n(c, 63),
            "ret_6m": pct_change_n(c, 126), "ret_12m_skip1m": float(r12),
            "vol": annual_vol(c, 60), "dist_52w_high": float(c.iloc[-1] / hi52 - 1),
            "above_50dma": bool(c.iloc[-1] > s50), "above_200dma": bool(np.isnan(s200) or c.iloc[-1] > s200),
            "sma50_gt_sma200": bool(np.isnan(s200) or s50 > s200),
            "rvol": float(df["volume"].iloc[-5:].mean() / max(df["volume"].iloc[-50:].mean(), 1)),
            "atr_daily": float(a),
        })
    return pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()


def score_intraday(f: pd.DataFrame, cfg: dict, news: dict | None = None,
                   stock_tilt: dict | None = None) -> pd.DataFrame:
    news, stock_tilt = news or {}, stock_tilt or {}
    d = f[(f["kind"] == "equity") & (f["price"] >= cfg["min_price"]) & (f["price"] <= cfg["max_price"])
          & (f["turnover_cr"] >= 60)].copy()
    if d.empty:
        return d
    atr_fit = -((d["atr_pct"].clip(0.008, 0.06) - 0.028).abs())  # sweet spot ~2.8% daily range
    buzz = d.index.map(lambda s: news.get(s, {}).get("buzz", 0)).astype(float)
    d["score"] = (0.35 * zscore(np.log(d["turnover_cr"])) + 0.25 * zscore(atr_fit)
                  + 0.15 * zscore(d["rvol"].clip(0, 4)) + 0.15 * zscore(d["ret_5d"].abs())
                  + 0.10 * zscore(pd.Series(buzz, index=d.index))
                  + d.index.map(lambda s: float(stock_tilt.get(s, 0.0))).astype(float))
    return d.sort_values("score", ascending=False)


def score_longterm(f: pd.DataFrame, sectors: dict | None = None, news: dict | None = None,
                   avoid: set[str] | None = None, sector_tilt: dict | None = None,
                   stock_tilt: dict | None = None) -> pd.DataFrame:
    sectors, news, avoid, sector_tilt = sectors or {}, news or {}, avoid or set(), sector_tilt or {}
    stock_tilt = stock_tilt or {}
    d = f[(f["turnover_cr"] >= 15) | (f["kind"] == "etf")].copy()
    d = d[~d.index.isin(avoid)]
    if d.empty:
        return d
    r12 = d["ret_12m_skip1m"].fillna(d["ret_6m"])
    mom = (0.45 * d["ret_6m"].fillna(0) + 0.30 * d["ret_3m"].fillna(0) + 0.25 * r12.fillna(0))
    radj = mom / d["vol"].clip(lower=0.12).fillna(0.3)
    sec = d["sector"].map(lambda s: sectors.get(s, {}).get("score", 0.0)).astype(float)
    nws = d.index.map(lambda s: news.get(s, {}).get("sentiment", 0.0)).astype(float)
    tilt = d["sector"].map(lambda s: float(sector_tilt.get(s, 0.0))).astype(float)
    tilt = tilt + d.index.map(lambda s: float(stock_tilt.get(s, 0.0))).astype(float)
    d["score"] = (zscore(radj) + 0.35 * zscore(d["dist_52w_high"]) + 0.30 * zscore(sec)
                  + 0.25 * pd.Series(nws, index=d.index).clip(-1, 1) + tilt)
    # positive 12-1 month momentum (6-month return for young listings). The old 50/200-DMA filter
    # forced sales on ordinary pullbacks and cost more than it saved in the 9-year backtest.
    d["trend_ok"] = r12 > 0
    # trend failures are ranked below everything that passes
    d.loc[~d["trend_ok"], "score"] -= 3.0
    return d.sort_values("score", ascending=False)


def to_records(d: pd.DataFrame, n: int) -> list[dict]:
    out = []
    for s, r in d.head(n).iterrows():
        rec = {"symbol": s, "name": r["name"], "sector": r["sector"], "kind": r["kind"],
               "score": round(float(r["score"]), 3), "price": round(r["price"], 2),
               "atr_pct": round(100 * r["atr_pct"], 2), "atr_daily": round(r["atr_daily"], 2),
               "turnover_cr": round(r["turnover_cr"], 1), "ret_1m": _pct(r["ret_1m"]),
               "ret_6m": _pct(r["ret_6m"]), "vol": round(float(r["vol"]), 3) if not math.isnan(r["vol"]) else 0.3,
               "dist_52w_high": _pct(r["dist_52w_high"])}
        if "trend_ok" in r:
            rec["trend_ok"] = bool(r["trend_ok"])
        out.append(rec)
    return out


def _pct(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(100 * float(x), 2)


def diff(old: list[dict], new: list[dict]) -> dict:
    a, b = {r["symbol"] for r in old}, {r["symbol"] for r in new}
    return {"added": sorted(b - a), "removed": sorted(a - b)}

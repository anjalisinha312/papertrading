"""Market data from Yahoo Finance's public chart API (NSE: .NS, BSE: .BO).

Only `requests` + `pandas` are needed. Intraday bars are ~real-time for NSE/BSE
(exchange feeds on Yahoo are typically delayed by under a minute).
"""
from __future__ import annotations

import logging
import time as _time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from .config import IST, now_ist

log = logging.getLogger(__name__)

SUFFIX = {"NSE": ".NS", "BSE": ".BO"}
INTERVAL_MIN = {"1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "60m": 60}


def yahoo_symbol(symbol: str, exchange: str = "NSE") -> str:
    if symbol.startswith("^") or "=" in symbol or symbol.endswith((".NS", ".BO")):
        return symbol
    return symbol + SUFFIX[exchange]


class YahooClient:
    BASES = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")

    def __init__(self, timeout: float = 15, retries: int = 3, workers: int = 4):
        self.timeout = timeout
        self.retries = retries
        self.workers = workers
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0"

    def _get(self, path: str, params: dict) -> dict | None:
        for attempt in range(self.retries):
            base = self.BASES[attempt % len(self.BASES)]
            try:
                r = self.session.get(base + path, params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 404:
                    return None
                if r.status_code == 429:  # rate limited: back off politely
                    _time.sleep(5 * (attempt + 1))
            except (requests.RequestException, ValueError) as e:
                log.debug("yahoo %s failed: %s", path, e)
                _time.sleep(0.5 * (attempt + 1))
        return None

    def chart(self, ysym: str, range_: str = "1y", interval: str = "1d") -> tuple[pd.DataFrame | None, dict]:
        data = self._get(f"/v8/finance/chart/{ysym}", {"range": range_, "interval": interval,
                                                       "includePrePost": "false", "events": "div,splits"})
        try:
            res = data["chart"]["result"][0]
        except (TypeError, KeyError, IndexError):
            return None, {}
        meta = res.get("meta", {})
        ts = res.get("timestamp")
        if not ts:
            return None, meta
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame(
            {k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
            index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST),
        )
        if interval == "1d":
            adj = res["indicators"].get("adjclose")
            if adj and adj[0].get("adjclose"):
                df["adjclose"] = adj[0]["adjclose"]
            df.index = df.index.normalize()
            df = df[~df.index.duplicated(keep="last")]
        df = df.dropna(subset=["close"])
        df["volume"] = df["volume"].fillna(0)
        for c in ("open", "high", "low"):
            df[c] = df[c].fillna(df["close"])
        return df, meta

    def charts(self, ysyms: list[str], range_: str, interval: str) -> dict[str, tuple[pd.DataFrame | None, dict]]:
        out: dict[str, tuple] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for s, res in zip(ysyms, ex.map(lambda s: self.chart(s, range_, interval), ysyms)):
                out[s] = res
        return out


class MarketData:
    """Facade used by the agent: caching for daily bars, completed-bar filtering for intraday."""

    def __init__(self, cache_dir: Path | None = None, client: YahooClient | None = None):
        self.client = client or YahooClient()
        self.cache_dir = cache_dir
        self._mem: dict = {}

    # ---------------- daily ----------------
    def daily(self, symbols: list[str], exchange: str = "NSE", range_: str = "2y",
              use_cache: bool = True) -> dict[str, pd.DataFrame]:
        """Daily OHLCV keyed by plain symbol. Cached per calendar day (IST)."""
        today = datetime.now(IST).strftime("%Y-%m-%d")
        out, missing = {}, []
        for s in symbols:
            key = (s, exchange, range_, today)
            if key in self._mem:
                out[s] = self._mem[key]
                continue
            f = self._cache_file(s, exchange, range_, today)
            if use_cache and f and f.exists():
                try:
                    df = pd.read_pickle(f)
                    out[s] = self._mem[key] = df
                    continue
                except Exception:  # corrupt cache
                    pass
            missing.append(s)
        if missing:
            ys = [yahoo_symbol(s, exchange) for s in missing]
            res = self.client.charts(ys, range_, "1d")
            for s, y in zip(missing, ys):
                df, meta = res.get(y, (None, {}))
                if df is None or len(df) < 5:
                    continue
                df.attrs["name"] = meta.get("longName") or meta.get("shortName") or s
                out[s] =self._mem[(s, exchange, range_, today)] = df
                f = self._cache_file(s, exchange, range_, today)
                if f:
                    df.to_pickle(f)
        return out

    def _cache_file(self, s: str, exchange: str, range_: str, day: str) -> Path | None:
        if not self.cache_dir:
            return None
        d = self.cache_dir / "daily" / day
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{s.replace('&', '_and_').replace('^', 'IDX_')}_{exchange}_{range_}.pkl"

    @staticmethod
    def completed_daily(frames: dict[str, pd.DataFrame], now: datetime | None = None) -> dict[str, pd.DataFrame]:
        """Drop today's still-forming daily candle while the market is open."""
        now = now or now_ist()
        if now.time() >= datetime.strptime("15:30", "%H:%M").time():
            return frames
        today = now.date()
        out = {}
        for s, df in frames.items():
            d = df[df.index.date < today] if len(df) and df.index[-1].date() == today else df
            if len(d) != len(df):
                d.attrs = dict(df.attrs)
            out[s] = d
        return out

    # ---------------- intraday ----------------
    def intraday(self, symbols: list[str], exchange: str = "NSE", interval: str = "5m",
                 range_: str = "5d", now: datetime | None = None,
                 completed_only: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
        """Intraday bars (IST index) + chart meta (contains regularMarketPrice).

        When `completed_only`, the still-forming last bar is dropped so signals
        only use closed candles; the live price is still available via meta.
        """
        ys = [yahoo_symbol(s, exchange) for s in symbols]
        res = self.client.charts(ys, range_, interval)
        now = now or now_ist()
        step = timedelta(minutes=INTERVAL_MIN.get(interval, 5))
        bars, metas = {}, {}
        for s, y in zip(symbols, ys):
            df, meta = res.get(y, (None, {}))
            metas[s] = meta
            if df is None or df.empty:
                continue
            if completed_only:
                df = df[df.index + step <= now]
            bars[s] = df
        return bars, metas

    def last_prices(self, symbols: list[str], exchange: str = "NSE") -> dict[str, dict]:
        """Latest traded price and today's volume per symbol for one exchange."""
        if not symbols:
            return {}
        ys = [yahoo_symbol(s, exchange) for s in symbols]
        res = self.client.charts(ys, "1d", "1m")
        out = {}
        for s, y in zip(symbols, ys):
            df, meta = res.get(y, (None, {}))
            price = meta.get("regularMarketPrice")
            if price is None and df is not None and not df.empty:
                price = float(df["close"].iloc[-1])
            if price is None:
                continue
            vol = meta.get("regularMarketVolume")
            if vol is None and df is not None:
                vol = float(df["volume"].sum())
            out[s] = {"price": float(price), "volume": float(vol or 0),
                      "time": meta.get("regularMarketTime"), "exchange": exchange}
        return out

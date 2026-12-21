"""End-to-end agent run on synthetic data (no network): premarket -> ticks -> square-off -> EOD."""
import os

import numpy as np
import pandas as pd
import pytest

from papertrader.agent import Agent
from papertrader.config import IST, Paths, load_settings
from papertrader.data import MarketData

DAY = "2026-12-01"  # a Tuesday


class FakeMD:
    completed_daily = staticmethod(MarketData.completed_daily)

    def __init__(self):
        rng = np.random.default_rng(7)
        self.daily_cache = {}
        self.rng = rng

    def _daily(self, s):
        if s not in self.daily_cache:
            idx = pd.bdate_range(end=pd.Timestamp(DAY) - pd.Timedelta(days=1), periods=400, tz=IST)
            drift = 0.0012 if sum(map(ord, s)) % 3 else -0.0004
            r = self.rng.normal(drift, 0.015, len(idx))
            c = 500 * np.exp(np.cumsum(r))
            df = pd.DataFrame({"open": c * 0.998, "high": c * 1.01, "low": c * 0.99, "close": c,
                               "volume": np.full(len(idx), 2e6)}, index=idx)
            df.attrs["name"] = f"{s} Ltd"
            self.daily_cache[s] = df
        return self.daily_cache[s]

    def daily(self, symbols, exchange="NSE", range_="2y", use_cache=True):
        return {s: self._daily(s) for s in symbols}

    def _intraday(self, s):
        idx = pd.date_range(f"{DAY} 09:15", f"{DAY} 15:25", freq="5min", tz=IST)
        base = float(self._daily(s)["close"].iloc[-1]) if not s.startswith("^") else 25000.0
        n = len(idx)
        path = np.full(n, base) * (1 + np.sin(np.arange(n) / 3) * 0.0005)
        vol = np.full(n, 10000.0)
        if sum(map(ord, s)) % 4 == 0 or s.startswith("^"):  # breakout names (and an up-trending index)
            path[9:] = base * np.linspace(1.002, 1.02, n - 9)
            vol[9] = 60000
        today = pd.DataFrame({"open": path * 0.9997, "high": path * 1.001, "low": path * 0.9985, "close": path,
                              "volume": vol}, index=idx)
        prev = today.copy()
        prev.index = prev.index - pd.Timedelta(days=1)
        prev[["open", "high", "low", "close"]] = prev[["open", "high", "low", "close"]].mul(
            base / prev["close"], axis=0)  # flat previous session
        return pd.concat([prev, today])

    def intraday(self, symbols, exchange="NSE", interval="5m", range_="5d", now=None, completed_only=True):
        bars, metas = {}, {}
        for s in symbols:
            df = self._intraday(s)
            df = df[df.index + pd.Timedelta(minutes=5) <= now]
            if df.empty:
                continue
            bars[s] = df
            metas[s] = {"regularMarketPrice": float(df["close"].iloc[-1])}
        return bars, metas

    def last_prices(self, symbols, exchange="NSE"):
        now = pd.Timestamp(os.environ["PAPERTRADER_NOW"]).tz_localize(IST)
        out = {}
        for s in symbols:
            df = self._intraday(s)
            df = df[df.index <= now]
            px = float(df["close"].iloc[-1]) if len(df) else float(self._daily(s)["close"].iloc[-1])
            out[s] = {"price": px * (1.0005 if exchange == "BSE" else 1.0), "volume": 5e6, "exchange": exchange}
        return out


@pytest.fixture
def agent(tmp_path, monkeypatch):
    s = load_settings()
    s["research"]["news_enabled"] = False
    s["tuner"]["enabled"] = False
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T08:50")
    return Agent(Paths(tmp_path), s, FakeMD())


def test_full_trading_day(agent, monkeypatch):
    plan = agent.premarket()
    assert plan["regime"] and 0 < plan["longterm_fraction"] < 1
    import json
    uni = json.load(open(agent.paths.universe))
    assert len(uni["intraday"]) == 50 and len(uni["longterm"]) == 50

    events = []
    for t in ("09:20", "09:40", "09:50", "10:05", "11:00", "13:00", "15:15"):
        monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T{t}")
        res = agent.tick()
        events += res.get("events", [])
    assert any(e.startswith("LT BUY") for e in events), events
    assert any(e.startswith("ENTRY") for e in events), events
    # every intraday position is closed by the 15:15 tick
    assert not agent.broker.book_positions("intraday")
    assert agent.broker.book_positions("longterm")

    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T15:45")
    out = agent.eod()
    assert out["status"] == "ok"
    eq = agent.broker.equity()
    assert abs(eq - agent.broker.state["initial_capital"]) < 0.1 * agent.broker.state["initial_capital"]
    assert (agent.paths.reports / "daily" / f"{DAY}.md").exists()
    assert (agent.paths.reports / "DASHBOARD.md").exists()
    # idempotent
    assert agent.eod()["status"] == "already done"


def test_market_filter_keeps_longterm_in_cash(agent, monkeypatch):
    import json
    agent.premarket()
    plan = json.load(open(agent.paths.plan))
    plan["nifty_above_200dma"] = False
    json.dump(plan, open(agent.paths.plan, "w"))
    events = []
    for t in ("09:50", "10:05"):
        monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T{t}")
        events += agent.tick().get("events", [])
    assert not any(e.startswith("LT BUY") for e in events), events
    assert not agent.broker.book_positions("longterm")


def test_intraday_sector_cap_limits_same_sector_entries(agent, monkeypatch):
    import json
    agent.premarket()
    uni = json.load(open(agent.paths.universe))
    for r in uni["intraday"]:
        r["sector"] = "Banks"  # every candidate in one sector
    json.dump(uni, open(agent.paths.universe, "w"))
    entries = []
    for t in ("09:40", "09:50", "10:05", "11:00"):
        monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T{t}")
        entries += [e for e in agent.tick().get("events", []) if e.startswith("ENTRY")]
    cap = agent.settings["intraday"]["max_trades_per_sector"]
    assert 1 <= len(entries) <= cap, entries

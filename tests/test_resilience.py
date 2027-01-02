"""Failure-mode tests: config validation, data outages, holidays, missed end-of-day, isolated errors."""
import csv
import json

import pandas as pd
import pytest

from papertrader.agent import Agent, sanitize_overrides
from papertrader.config import CONFIG_DIR, IST, Paths, load_settings
from papertrader.universe import load_seed

from test_agent_offline import DAY, FakeMD


# ---------------------------------------------------------------- config files
def test_settings_load_with_required_sections():
    s = load_settings()
    for section in ("account", "allocation", "intraday", "longterm", "execution", "costs", "research", "tuner"):
        assert section in s
    assert s["account"]["initial_capital"] >= 100000
    assert s["intraday"]["universe_size"] == 50 and s["longterm"]["universe_size"] == 50
    assert s["allocation"]["longterm_min"] <= s["allocation"]["longterm_base"] <= s["allocation"]["longterm_max"]


def test_overrides_file_is_valid_json_and_sane():
    raw = json.loads((CONFIG_DIR / "overrides.json").read_text())
    assert isinstance(raw, dict)
    if raw.get("expires"):
        pd.Timestamp(raw["expires"])  # must be a real date
    clean = sanitize_overrides({k: v for k, v in raw.items() if not k.startswith("_")})
    seed_sectors = {r["sector"] for r in load_seed()}
    for sec in clean["sector_tilt"]:
        assert sec in seed_sectors, f"unknown sector in overrides: {sec}"


def test_seed_universe_is_well_formed():
    seed = load_seed()
    syms = [r["symbol"] for r in seed]
    assert len(syms) == len(set(syms)) and len(syms) >= 150
    assert all(r["kind"] in ("equity", "etf") and r["sector"] for r in seed)


def test_sanitize_overrides_clamps_and_drops_garbage():
    out = sanitize_overrides({"avoid": ["sbin", 5, ""], "risk_multiplier": 9, "longterm_tilt": "x",
                              "intraday_bias": -3, "sector_tilt": {"Banks": 7, "IT": "bad"}, "note": "  hi "})
    assert out["avoid"] == ["SBIN"]
    assert out["risk_multiplier"] == 1.5 and out["longterm_tilt"] == 0.0 and out["intraday_bias"] == -0.6
    assert out["sector_tilt"] == {"Banks": 1.0, "IT": 0.0} and out["note"] == "hi"
    assert sanitize_overrides("not a dict") == {}


def test_stock_tilt_is_clamped_and_moves_both_rankings():
    import pandas as pd
    from papertrader import universe
    out = sanitize_overrides({"stock_tilt": {"sbin": 3, "INFY": -0.2, "": 1, "TCS": "x"}})
    assert out["stock_tilt"] == {"SBIN": 0.5, "INFY": -0.2, "TCS": 0.0}
    f = pd.DataFrame({"sector": ["Banks", "IT"], "kind": ["equity", "equity"], "name": ["A", "B"],
                      "price": [500.0, 500.0], "turnover_cr": [100.0, 100.0], "atr_pct": [0.028, 0.028],
                      "rvol": [1.0, 1.0], "ret_5d": [0.01, 0.01], "ret_3m": [0.1, 0.1], "ret_6m": [0.2, 0.2],
                      "ret_12m_skip1m": [0.3, 0.3], "vol": [0.25, 0.25], "dist_52w_high": [-0.05, -0.05]},
                     index=["SBIN", "INFY"])
    icfg = {"min_price": 50, "max_price": 20000}
    assert universe.score_intraday(f, icfg).loc["SBIN", "score"] == universe.score_intraday(f, icfg).loc["INFY", "score"]
    assert universe.score_intraday(f, icfg, stock_tilt=out["stock_tilt"]).index[0] == "SBIN"
    assert universe.score_longterm(f, stock_tilt={"INFY": 0.3}).index[0] == "INFY"


# ---------------------------------------------------------------- agent behaviour
@pytest.fixture
def agent(tmp_path, monkeypatch):
    s = load_settings()
    s["research"]["news_enabled"] = False
    s["tuner"]["enabled"] = False
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T08:50")
    a = Agent(Paths(tmp_path), s, FakeMD())
    a.premarket()
    return a


def test_feed_outage_is_not_treated_as_holiday(agent, monkeypatch):
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T10:30")
    agent.md.intraday = lambda *a, **k: ({}, {})  # feed returns nothing at all
    res = agent.tick()
    assert res["status"] == "no data"
    assert not agent._flag("holiday")


def test_stale_feed_after_open_marks_holiday(agent, monkeypatch):
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T10:30")
    orig = agent.md.intraday

    def yesterday_only(symbols, *a, now=None, **k):
        bars, metas = orig(symbols, *a, now=now, **k)
        return {s: df[df.index.date < pd.Timestamp(DAY).date()] for s, df in bars.items()}, metas

    agent.md.intraday = yesterday_only
    assert agent.tick()["status"] == "no data yet"
    assert agent._flag("holiday")
    assert agent.tick()["status"] == "holiday"


def test_error_in_one_part_does_not_block_the_rest(agent, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated bug")

    agent._enter_intraday = boom
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T10:05")
    res = agent.tick()
    assert any(e.startswith("ERROR in intraday entries") for e in res["events"])
    assert any(e.startswith("LT BUY") for e in res["events"])  # long-term still rebalanced


def test_premarket_failure_falls_back_to_previous_plan(agent, monkeypatch):
    agent.agent_state.pop("premarket")  # pretend today's premarket hasn't run

    def broken(*a, **k):
        raise RuntimeError("research source down")

    agent.premarket = broken
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T10:05")
    assert agent.tick()["status"] == "ok"


def test_missed_end_of_day_is_settled_next_morning(agent, monkeypatch):
    monkeypatch.setenv("PAPERTRADER_NOW", f"{DAY}T11:00")
    agent.tick()
    sym = json.load(open(agent.paths.universe))["intraday"][0]["symbol"]
    if not agent.broker.book_positions("intraday"):
        px = agent.md.last_prices([sym])[sym]["price"]
        agent.broker.open_position("intraday", sym, "NSE", "LONG", 5, px, "test",
                                   {"stop": px * 0.98, "target": px * 1.05, "risk": px * 0.02})
    agent.save()
    # no ticks or EOD after 11:00 ... next trading day's first run
    nxt = (pd.Timestamp(DAY) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    monkeypatch.setenv("PAPERTRADER_NOW", f"{nxt}T08:45")
    fresh = Agent(agent.paths, agent.settings, agent.md)
    fresh.premarket()
    assert not fresh.broker.book_positions("intraday")
    rows = list(csv.DictReader(open(agent.paths.journal / "equity.csv")))
    assert rows[-1]["date"] == DAY
    trades = list(csv.DictReader(open(agent.paths.journal / "trades.csv")))
    assert any(t["reason"] == "broker auto square-off" for t in trades)
    assert fresh.agent_state["eod"] == DAY

import numpy as np
import pandas as pd
import pytest

from papertrader.broker import InsufficientFunds, PaperBroker
from papertrader.config import IST, Paths, load_settings
from papertrader.costs import CostModel
from papertrader.strategies import intraday as ID
from papertrader.strategies import longterm as LT


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def broker(tmp_path, settings):
    return PaperBroker(Paths(tmp_path), settings)


def test_costs_intraday_and_delivery(settings):
    cm = CostModel(settings["costs"])
    buy = cm.order_charges("MIS", "BUY", "NSE", 100, 1000.0)  # 1 lakh notional
    sell = cm.order_charges("MIS", "SELL", "NSE", 100, 1000.0)
    assert buy.brokerage == pytest.approx(20.0)  # capped at 20
    assert buy.stt == 0 and sell.stt == pytest.approx(25.0)
    assert buy.stamp == pytest.approx(3.0)
    d_buy = cm.order_charges("CNC", "BUY", "BSE", 100, 1000.0)
    d_sell = cm.order_charges("CNC", "SELL", "BSE", 100, 1000.0)
    assert d_buy.stt == pytest.approx(100.0) and d_buy.stamp == pytest.approx(15.0)
    assert d_sell.dp == pytest.approx(15.93)
    assert d_buy.exchange == pytest.approx(3.75)  # BSE rate
    assert 0.002 < cm.round_trip_pct("CNC", 1000.0, 100) < 0.003


def test_long_mis_round_trip_accounting(broker):
    start = broker.equity()
    broker.open_position("intraday", "SBIN", "NSE", "LONG", 100, 800.0, "test",
                         {"stop": 790, "target": 820, "risk": 10})
    pos = broker.positions["MIS:SBIN"]
    assert pos["margin"] == pytest.approx(pos["avg"] * 100 / 5)
    broker.mark("SBIN", 810.0)
    assert broker.equity() == pytest.approx(start + (810 - pos["avg"]) * 100 - pos["entry_charges"], rel=1e-9)
    net = broker.close_position("MIS:SBIN", 810.0, "target")
    assert "MIS:SBIN" not in broker.positions
    assert broker.equity() == pytest.approx(broker.cash)
    assert broker.cash == pytest.approx(start + net)
    assert broker.state["realized"]["intraday"] == pytest.approx(net)


def test_short_mis_profit_when_price_falls(broker):
    start = broker.cash
    broker.open_position("intraday", "TCS", "NSE", "SHORT", 10, 3000.0, "test", {"stop": 3030, "target": 2950, "risk": 30})
    net = broker.close_position("MIS:TCS", 2950.0, "target")
    assert net > 0
    assert broker.cash == pytest.approx(start + net)


def test_cnc_partial_close_and_shorting_rules(broker):
    broker.open_position("longterm", "ITC", "NSE", "LONG", 20, 400.0, "buy")
    with pytest.raises(ValueError):
        broker.open_position("longterm", "ITC", "NSE", "SHORT", 5, 400.0, "nope")
    broker.close_position("CNC:ITC", 420.0, "trim", exchange="BSE", qty=5)
    assert broker.positions["CNC:ITC"]["qty"] == 15
    broker.close_position("CNC:ITC", 420.0, "exit")
    assert not broker.positions
    assert broker.equity() == pytest.approx(broker.cash)


def test_insufficient_funds(broker):
    with pytest.raises(InsufficientFunds):
        broker.open_position("longterm", "MRF", "NSE", "LONG", 2, broker.cash, "too big")


def test_routing_prefers_cheaper_exchange_for_buys(broker):
    quotes = {"NSE": {"price": 100.5, "volume": 1e7}, "BSE": {"price": 100.0, "volume": 1e7}}
    ex, px = broker.route("X", "BUY", 10, "CNC", quotes)
    assert ex == "BSE" and px == 100.0
    ex, _ = broker.route("X", "SELL", 10, "CNC", quotes)
    assert ex == "NSE"
    # illiquid BSE book is skipped
    quotes["BSE"]["volume"] = 5
    ex, _ = broker.route("X", "BUY", 10, "CNC", quotes)
    assert ex == "NSE"


def test_manage_bar_stop_target_and_trailing(settings):
    p = {**settings["intraday"]["params"], "exit_mode": "trail"}
    pos = {"qty": 10, "avg": 100.0, "stop": 99.0, "target": 102.0, "risk": 1.0, "high_water": 100.0}
    assert ID.manage_bar(pos, 100, 100.5, 99.5, 100.2, 0.3, p) is None
    assert ID.manage_bar(pos, 100.2, 101.2, 100.1, 101.1, 0.3, p) is None  # >= 1R: breakeven + trail
    assert pos["stop"] > 100.0
    px, why = ID.manage_bar(pos, 100.9, 100.95, 100.0, 100.1, 0.3, p)
    assert px == pytest.approx(pos["stop"]) and "trailing" in why
    pos2 = {"qty": -10, "avg": 100.0, "stop": 101.0, "target": 98.0, "risk": 1.0, "low_water": 100.0}
    px, why = ID.manage_bar(pos2, 99.0, 99.2, 97.5, 97.8, 0.3, p)
    assert why == "target" and px == 98.0


def test_manage_bar_fixed_exits_let_winners_run(settings):
    p = {**settings["intraday"]["params"], "exit_mode": "fixed"}
    pos = {"qty": 10, "avg": 100.0, "stop": 99.0, "target": 103.0, "risk": 1.0, "high_water": 100.0}
    assert ID.manage_bar(pos, 100.2, 101.8, 100.1, 101.7, 0.3, p) is None  # > 1R: stop is not moved
    assert pos["stop"] == 99.0
    assert ID.manage_bar(pos, 101.5, 101.6, 100.2, 100.3, 0.3, p) is None  # pullback does not exit
    px, why = ID.manage_bar(pos, 101.0, 103.5, 100.9, 103.2, 0.3, p)
    assert why == "target" and px == 103.0


def test_stale_tuned_params_are_dropped_after_a_rule_change(tmp_path):
    import json
    from papertrader.agent import Agent

    settings = load_settings()
    agent = Agent(Paths(tmp_path), settings)
    agent.paths.params.parent.mkdir(parents=True, exist_ok=True)
    old = {"params": {"exit_mode": "trail", "target_r": 2.5}, "scale": 0.5}
    agent.paths.params.write_text(json.dumps(old))
    assert agent.params()["exit_mode"] == settings["intraday"]["params"]["exit_mode"]
    current = {**old, "version": settings["intraday"]["params_version"]}
    agent.paths.params.write_text(json.dumps(current))
    assert agent.params()["exit_mode"] == "trail" and agent.params()["target_r"] == 2.5


def _intraday_day(breakout=True):
    idx = pd.date_range("2026-12-01 09:15", "2026-12-01 15:25", freq="5min", tz=IST)
    n = len(idx)
    close = np.full(n, 100.0) + np.sin(np.arange(n)) * 0.1
    vol = np.full(n, 1000.0)
    if breakout:
        close[9:] = np.linspace(100.3, 102.0, n - 9)
        vol[9] = 5000
    df = pd.DataFrame({"open": close - 0.05, "high": close + 0.1, "low": close - 0.15, "close": close,
                       "volume": vol}, index=idx)
    df.iloc[0, df.columns.get_loc("open")] = 100.0
    return df


def test_orb_signal_detected_on_breakout(settings):
    p = {**settings["intraday"]["params"], "mode": "orb"}
    df = ID.add_features(_intraday_day())
    info = ID.signal_bars(df, p)
    assert info["longs"][9] and not info["shorts"].any()
    flat = ID.signal_bars(ID.add_features(_intraday_day(breakout=False)), p)
    assert not flat["longs"].any()
    cut = df.iloc[:11]
    sig = ID.live_signal("X", cut, float(cut["close"].iloc[-1]), p, settings["intraday"],
                         {"above_vwap": True, "ret": 0.0})
    assert sig is not None and sig.direction == "LONG" and sig.stop < sig.entry < sig.target


def test_longterm_targets_respect_caps(settings):
    cfg = settings["longterm"]
    ranked = [{"symbol": f"S{i}", "price": 500.0, "vol": 0.3, "trend_ok": True, "sector": f"sec{i % 2}",
               "score": 10 - i} for i in range(12)]
    t = LT.target_portfolio(ranked, 100000, cfg, held=set())
    assert 0 < len(t) <= cfg["max_positions"]
    assert all(v <= cfg["max_weight"] * 100000 + 1e-6 for v in t.values())
    assert sum(v for v in t.values()) <= 100000 + 1e-6
    secs = [int(s[1:]) % 2 for s in t]
    assert max(secs.count(0), secs.count(1)) <= cfg["max_per_sector"]
    trail_cfg = {**cfg, "trail_atr": 3.0, "hard_stop_pct": 0.10}
    pos = {"avg": 100.0, "highest_close": 120.0, "atr": 3.0}
    assert LT.stop_hit(pos, 110.0, trail_cfg) is not None  # 120 - 3*3 = 111
    assert LT.stop_hit(pos, 115.0, trail_cfg) is None
    assert "hard stop" in LT.stop_hit({"avg": 100.0, "highest_close": 100.0, "atr": 0}, 89.0, trail_cfg)
    # live rules: no trailing stop, only the catastrophe stop
    assert cfg["trail_atr"] == 0 and LT.stop_hit(pos, 100.5, cfg) is None
    assert "hard stop" in LT.stop_hit(pos, 100 * (1 - cfg["hard_stop_pct"]) - 0.01, cfg)


def test_longterm_full_rebalance_schedule(settings):
    cfg = settings["longterm"]
    assert cfg["rebalance_frequency"] == "monthly"
    due = lambda today, last, held=True, dep=False, wd=0: LT.full_rebalance_due(today, last, held, dep, cfg, wd)
    assert due("2026-12-01", "2026-11-02")          # first trading day of a new month
    assert not due("2026-12-07", "2026-12-01")      # later in the same month, even on a Monday
    assert due("2026-12-08", "2026-12-01", held=False)  # empty book
    assert due("2026-12-08", "2026-12-01", dep=True)    # new capital
    assert due("2026-12-08", None)                   # first run under new rules
    weekly = {**cfg, "rebalance_frequency": "weekly"}
    assert LT.full_rebalance_due("2026-12-07", "2026-11-30", True, False, weekly, 0)
    assert not LT.full_rebalance_due("2026-12-08", "2026-12-07", True, False, weekly, 1)


def test_raising_capital_adds_a_deposit(tmp_path):
    import copy
    from papertrader.broker import PaperBroker
    from papertrader.config import Paths, load_settings
    paths = Paths(tmp_path)
    s = load_settings()
    s1 = copy.deepcopy(s); s1["account"]["initial_capital"] = 100000.0
    b = PaperBroker(paths, s1); b.save()
    assert b.cash == 100000.0 and not b.state.get("deposits")
    s2 = copy.deepcopy(s); s2["account"]["initial_capital"] = 500000.0
    b2 = PaperBroker(paths, s2)
    assert b2.cash == 500000.0 and b2.state["initial_capital"] == 500000.0
    assert sum(d["amount"] for d in b2.state["deposits"]) == 400000.0
    assert PaperBroker(paths, s2).cash == 500000.0      # applied once, not on every load
    s3 = copy.deepcopy(s); s3["account"]["initial_capital"] = 50000.0
    assert PaperBroker(paths, s3).cash == 500000.0      # lowering it never withdraws


def test_dashboard_daily_pnl_excludes_deposits(tmp_path):
    import csv
    import json
    import sys
    sys.path.insert(0, "tools")
    import dashboard_export as DE
    (tmp_path / "state").mkdir()
    (tmp_path / "journal").mkdir()
    (tmp_path / "state/portfolio.json").write_text(json.dumps(
        {"initial_capital": 500000, "deposits": [{"date": "2026-12-04", "amount": 400000}]}))
    (tmp_path / "state/status.json").write_text(json.dumps(
        {"time": "2026-12-07T11:00:00+05:30", "equity": 510000, "cash": 0, "positions": []}))
    cols = ["date", "equity", "cash", "intraday_realized", "longterm_realized", "longterm_value",
            "charges_paid", "open_positions", "longterm_total"]
    with open(tmp_path / "journal/equity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerow(["2026-12-03", 99000, 0, -500, 0, 0, 100, 0, -500])
        w.writerow(["2026-12-04", 506000, 0, 4500, 0, 0, 300, 0, 1500])
    with open(tmp_path / "journal/trades.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exit_ts", "book", "symbol", "direction", "qty", "entry_ts", "entry_exchange", "entry_price",
                    "exit_exchange", "exit_price", "gross_pnl", "charges", "net_pnl", "return_pct", "reason"])
        w.writerow(["2026-12-07T10:00:00+05:30", "intraday", "X", "LONG", 1, "", "NSE", 1, "NSE", 2, 0, 0, 3000, 1, "t"])
    rows = DE.build(tmp_path)["daily_pnl"]
    assert [r["date"] for r in rows] == ["2026-12-07", "2026-12-04", "2026-12-03"]
    today, dec4, dec3 = rows
    assert dec3["profit"] == -1000          # 99,000 + 400,000 later deposit vs 500,000 start
    assert dec4["profit"] == 7000           # the 400,000 deposit is not profit
    assert dec4["intraday"] == 5000 and dec4["intraday"] + dec4["longterm"] == dec4["profit"]
    assert today["status"] == "so far" and today["profit"] == 4000 and today["intraday"] == 3000


def test_tuner_switches_params_only_on_a_clear_win():
    from papertrader.tuner import clearly_better
    tcfg = {"adopt_min_test_trades": 15, "adopt_min_gain_abs": 1000.0, "adopt_min_gain_frac": 0.10}
    cur = {"net": 4000.0, "trades": 90, "profit_factor": 1.10}
    assert not clearly_better({"net": 4300.0, "trades": 90, "profit_factor": 1.12}, cur, tcfg)[0]  # noise
    assert not clearly_better({"net": 9000.0, "trades": 8, "profit_factor": 1.5}, cur, tcfg)[0]    # too few trades
    assert not clearly_better({"net": 6000.0, "trades": 90, "profit_factor": 1.05}, cur, tcfg)[0]  # worse PF
    assert not clearly_better({"net": -10.0, "trades": 90, "profit_factor": 0.9},
                              {"net": -5000.0, "trades": 90, "profit_factor": 0.7}, tcfg)[0]     # still losing
    assert clearly_better({"net": 6000.0, "trades": 90, "profit_factor": 1.20}, cur, tcfg)[0]

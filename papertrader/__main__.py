"""CLI: python -m papertrader <command>

  premarket [--force] [--no-tune]   daily research, universe refresh, tuning, capital plan
  tick                              one trading cycle (manage, enter, long-term rebalance)
  eod [--force]                     square-off check, mark-to-market, reports
  auto                              do whatever the clock calls for (premarket / tick / eod) - for cron
  run [--interval 120]              daemon: premarket + ticks + eod every trading day
  tune                              run the intraday walk-forward tuner now
  status                            print equity and open positions
  reset --yes                       wipe runtime state (start a fresh month)
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys

from .agent import Agent
from .config import MARKET_CLOSE, MARKET_OPEN, Paths, now_ist, parse_hhmm, read_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="papertrader")
    ap.add_argument("command", choices=["premarket", "tick", "eod", "auto", "run", "tune", "status", "reset"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    if a.command == "reset":
        p = Paths()
        if not a.yes:
            print(f"refusing to wipe {p.home} without --yes")
            return 1
        for d in (p.state, p.journal, p.reports, p.research):
            shutil.rmtree(d, ignore_errors=True)
        print(f"reset {p.home}")
        return 0

    agent = Agent()
    if a.command == "premarket":
        plan = agent.premarket(force=a.force, run_tuner=False if a.no_tune else None)
        print(json.dumps({k: plan[k] for k in ("date", "regime", "longterm_fraction", "intraday_fraction",
                                                 "risk_multiplier", "intraday_bias")}, indent=2))
    elif a.command == "tick":
        res = agent.tick()
        print(json.dumps(res, indent=2, default=str))
    elif a.command == "eod":
        print(json.dumps(agent.eod(force=a.force), indent=2, default=str))
    elif a.command == "auto":
        now = now_ist()
        if now.weekday() >= 5:
            print("weekend: nothing to do")
        elif now.time() < MARKET_OPEN:
            if now.time() >= parse_hhmm("08:00"):
                agent.premarket()
            print("premarket done" if agent._flag("premarket") else "too early")
        elif now.time() <= MARKET_CLOSE:
            print(json.dumps(agent.tick(), indent=2, default=str))
        else:
            if not agent._flag("premarket") and not agent._flag("eod"):
                print("no session today")
            print(json.dumps(agent.eod(), indent=2, default=str))
    elif a.command == "run":
        agent.run(a.interval)
    elif a.command == "tune":
        uni = read_json(agent.paths.universe, {}) or {}
        syms = [r["symbol"] for r in uni.get("intraday", [])]
        if not syms:
            print("run premarket first")
            return 1
        res = agent._tune(syms)
        print(json.dumps({k: res.get(k) for k in ("adopted", "candidate", "candidate_test", "current_test",
                                                  "top_train")}, indent=2, default=str))
    elif a.command == "status":
        b = agent.broker
        print(f"equity {b.equity():,.2f}  cash {b.cash:,.2f}  charges {b.state['charges_paid']:,.2f}")
        for k, p in b.positions.items():
            print(f"  {k:24s} {p['qty']:>6} @ {p['avg']:.2f} mark {b.mark_price(p):.2f} "
                  f"u/r {b.unrealized(p):+,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

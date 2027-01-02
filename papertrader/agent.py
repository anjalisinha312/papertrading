"""The trading agent: premarket research/planning, live ticks, end-of-day bookkeeping.

Every entry point is idempotent and state lives on disk, so it can run as a
long-lived daemon (`run`) or as independent scheduled invocations (`tick`),
e.g. from GitHub Actions.
"""
from __future__ import annotations

import csv
import logging
import time as _time
from datetime import datetime

import numpy as np
import pandas as pd

from . import report, universe
from .broker import InsufficientFunds, PaperBroker
from .config import MARKET_CLOSE, MARKET_OPEN, Paths, load_settings, now_ist, parse_hhmm, read_json, write_json
from .data import MarketData
from .research import Researcher
from .strategies import intraday as ID
from .strategies import longterm as LT
from .tuner import tune

log = logging.getLogger("papertrader")


def _num(v, lo: float, hi: float, default: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if x != x else float(min(max(x, lo), hi))


def sanitize_overrides(ov: dict) -> dict:
    """Clamp discretionary overrides to safe ranges; drop malformed values."""
    if not isinstance(ov, dict):
        return {}
    syms = lambda v: [str(x).strip().upper() for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []
    tilt = ov.get("sector_tilt") if isinstance(ov.get("sector_tilt"), dict) else {}
    stilt = ov.get("stock_tilt") if isinstance(ov.get("stock_tilt"), dict) else {}
    out = {
        "avoid": syms(ov.get("avoid")),
        "add_symbols": syms(ov.get("add_symbols")),
        "sector_tilt": {str(k): _num(v, -1.0, 1.0, 0.0) for k, v in tilt.items()},
        # research's per-stock view: a bounded score nudge in both rankings (at most 15 names)
        "stock_tilt": {str(k).strip().upper(): _num(v, -0.5, 0.5, 0.0)
                       for k, v in list(stilt.items())[:15] if isinstance(k, str) and k.strip()},
        "risk_multiplier": _num(ov.get("risk_multiplier", 1.0), 0.3, 1.5, 1.0),
        "longterm_tilt": _num(ov.get("longterm_tilt", 0.0), -0.2, 0.2, 0.0),
        "intraday_bias": _num(ov.get("intraday_bias", 0.0), -0.6, 0.6, 0.0),
    }
    if isinstance(ov.get("note"), str) and ov["note"].strip():
        out["note"] = ov["note"].strip()[:500]
    return out


class Agent:
    def __init__(self, paths: Paths | None = None, settings: dict | None = None, md: MarketData | None = None):
        self.paths = paths or Paths()
        self.settings = settings or load_settings()
        self.md = md or MarketData(cache_dir=self.paths.cache)
        self.broker = PaperBroker(self.paths, self.settings)
        self.agent_state = read_json(self.paths.agent, {})

    # ================================================================ helpers
    def _flag(self, name: str, day: str | None = None) -> bool:
        return self.agent_state.get(name) == (day or now_ist().strftime("%Y-%m-%d"))

    def _set_flag(self, name: str) -> None:
        self.agent_state[name] = now_ist().strftime("%Y-%m-%d")
        write_json(self.paths.agent, self.agent_state)

    def params(self) -> dict:
        base = dict(self.settings["intraday"]["params"])
        live = read_json(self.paths.params, {}) or {}
        # tuned params from an older strategy version are dropped so a rule change in settings takes effect
        if live.get("version") == self.settings["intraday"].get("params_version", 1):
            base.update(live.get("params", {}))
        return base

    def overrides(self) -> dict:
        """Research overrides: config/overrides.json (in the repo) updated by runtime/state/overrides.json."""
        from .config import CONFIG_DIR

        ov = read_json(CONFIG_DIR / "overrides.json", {}) or {}
        ov = {k: v for k, v in ov.items() if not k.startswith("_")}
        expires = ov.pop("expires", None)
        if expires and now_ist().strftime("%Y-%m-%d") > expires:
            ov = {}
        ov.update(read_json(self.paths.overrides, {}) or {})
        return sanitize_overrides(ov)

    def save(self) -> None:
        self.broker.save()
        write_json(self.paths.agent, self.agent_state)

    # ================================================================ premarket
    def premarket(self, force: bool = False, run_tuner: bool | None = None) -> dict:
        today = now_ist().strftime("%Y-%m-%d")
        if self._flag("premarket") and not force:
            return read_json(self.paths.plan, {})
        self.catch_up()
        log.info("premarket: research + universe refresh for %s", today)
        seed = universe.load_seed()
        ov = self.overrides()
        stock_tilt = ov.get("stock_tilt", {})
        extra = [{"symbol": s, "sector": "Custom", "kind": "equity"}
                 for s in dict.fromkeys(ov.get("add_symbols", []) + [k for k, v in stock_tilt.items() if v > 0])]
        seed += [e for e in extra if e["symbol"] not in {r["symbol"] for r in seed}]
        syms = [r["symbol"] for r in seed]
        daily = self.md.completed_daily(self.md.daily(syms, "NSE", "2y"))
        as_of = pd.Timestamp(now_ist()).normalize()
        feats = universe.features(daily, seed, as_of)
        if feats.empty:
            raise RuntimeError("no market data available for the seed universe")
        sectors = {r["symbol"]: r["sector"] for r in seed}
        names = feats["name"].to_dict()

        # preliminary ranking decides which names get a per-stock news lookup
        icfg, lcfg = self.settings["intraday"], self.settings["longterm"]
        pre_i = universe.score_intraday(feats, icfg)
        pre_l = universe.score_longterm(feats)
        news_syms = list(dict.fromkeys(list(pre_l.index[:40]) + list(pre_i.index[:40]) + self._held_symbols()))
        research = Researcher(self.md, self.settings).run(daily, sectors, names, news_syms, self.settings)

        avoid = set(ov.get("avoid", []))
        intr = universe.score_intraday(feats, icfg, research["stock_news"], stock_tilt)
        intr = intr[~intr.index.isin(avoid)]
        lt = universe.score_longterm(feats, research["sectors"], research["stock_news"], avoid,
                                     ov.get("sector_tilt", {}), stock_tilt)
        old = read_json(self.paths.universe, {}) or {}
        uni = {"date": today, "intraday": universe.to_records(intr, icfg["universe_size"]),
               "longterm": universe.to_records(lt, lcfg["universe_size"])}
        # BSE availability for smart order routing
        chosen = sorted({r["symbol"] for r in uni["intraday"] + uni["longterm"]})
        bse = self.md.last_prices(chosen, "BSE")
        for r in uni["intraday"] + uni["longterm"]:
            q = bse.get(r["symbol"])
            r["bse"] = bool(q and q.get("price"))
        uni["changes"] = {"intraday": universe.diff(old.get("intraday", []), uni["intraday"]),
                          "longterm": universe.diff(old.get("longterm", []), uni["longterm"])}
        uni["overlap"] = sorted({r["symbol"] for r in uni["intraday"]} & {r["symbol"] for r in uni["longterm"]})
        write_json(self.paths.universe, uni)

        # refresh ATR for existing long-term holdings (trailing stops)
        for p in self.broker.book_positions("longterm").values():
            if p["symbol"] in feats.index:
                p["atr"] = float(feats.loc[p["symbol"], "atr_daily"])

        tuning = None
        tcfg = self.settings["tuner"]
        if run_tuner is None:
            last = (read_json(self.paths.params, {}) or {}).get("tuned_on")
            run_tuner = tcfg["enabled"] and last != today
        if run_tuner:
            try:
                tuning = self._tune([r["symbol"] for r in uni["intraday"]])
            except Exception as e:  # tuning must never block trading
                log.exception("tuner failed: %s", e)
                tuning = {"adopted": False, "reason": f"error: {e}"}

        plan = self._plan(research, tuning)
        write_json(self.paths.research / f"{today}.json", research)
        report.write_research(self.paths, research, uni, plan)
        write_json(self.paths.plan, plan)
        self._set_flag("premarket")
        self.save()
        return plan

    def _held_symbols(self) -> list[str]:
        return sorted({p["symbol"] for p in self.broker.positions.values()})

    def _tune(self, symbols: list[str]) -> dict:
        current = self.params()
        res = tune(self.md, symbols, current, self.settings)
        live = read_json(self.paths.params, {}) or {}
        hist = live.get("history", [])
        hist.append({"date": now_ist().strftime("%Y-%m-%d"), "adopted": res.get("adopted"),
                     "candidate": res.get("candidate"), "test": res.get("candidate_test"),
                     "current_test": res.get("current_test")})
        write_json(self.paths.params, {"params": res.get("params", current), "scale": res.get("scale", 0.5),
                                       "version": self.settings["intraday"].get("params_version", 1),
                                       "tuned_on": now_ist().strftime("%Y-%m-%d"),
                                       "last_result": res, "history": hist[-60:]})
        log.info("tuner: adopted=%s candidate=%s", res.get("adopted"), res.get("candidate"))
        return res

    def _book_performance(self) -> tuple[float, float]:
        """Trailing return of each book over the lookback (fraction of capital)."""
        n = self.settings["allocation"]["performance_lookback_days"]
        path = self.paths.journal / "equity.csv"
        if not path.exists():
            return 0.0, 0.0
        rows = list(csv.DictReader(open(path)))[-(n + 1):]
        if len(rows) < 3:
            return 0.0, 0.0
        eq = float(rows[-1]["equity"]) or 1.0
        try:
            d_id = float(rows[-1]["intraday_realized"]) - float(rows[0]["intraday_realized"])
            d_lt = float(rows[-1]["longterm_total"]) - float(rows[0]["longterm_total"])
        except (KeyError, ValueError):
            return 0.0, 0.0
        return d_id / eq, d_lt / eq

    def _plan(self, research: dict, tuning: dict | None) -> dict:
        a = self.settings["allocation"]
        reg = research["regime"]
        ov = self.overrides()
        perf_id, perf_lt = self._book_performance()
        perf_tilt = float(np.clip((perf_lt - perf_id) * 5, -a["performance_tilt_max"], a["performance_tilt_max"]))
        # out-of-sample edge of the intraday strategy (from the tuner): weak edge -> less intraday risk,
        # and the unused capital goes to the long-term book
        edge = float((read_json(self.paths.params, {}) or {}).get("scale", 0.75))
        lt = (a["longterm_base"] + reg["longterm_tilt"] + perf_tilt + float(ov.get("longterm_tilt", 0.0))
              + (1.0 - edge) * 0.25)
        lt = float(np.clip(lt, a["longterm_min"], a["longterm_max"]))
        risk_mult = float(reg["risk_multiplier"]) * float(ov.get("risk_multiplier", 1.0)) * edge
        above200 = None if not reg.get("sma200") else bool(reg["nifty"] > reg["sma200"])
        bias = float(np.clip(reg["intraday_bias"] + float(ov.get("intraday_bias", 0.0)), -1, 1))
        return {"date": research["date"], "regime": reg["label"], "regime_score": reg["score"],
                "longterm_fraction": round(lt, 3), "intraday_fraction": round(1 - lt - a["cash_buffer"], 3),
                "risk_multiplier": round(risk_mult, 2), "intraday_bias": round(bias, 2),
                "intraday_edge_scale": edge, "nifty_above_200dma": above200 is not False,
                "performance": {"intraday": round(perf_id, 4), "longterm": round(perf_lt, 4),
                                "tilt_to_longterm": round(perf_tilt, 3)},
                "intraday_params": self.params(), "tuning": tuning and {k: tuning.get(k) for k in
                                                                       ("adopted", "candidate", "candidate_test",
                                                                        "current_test", "reason")},
                "notes": research.get("notes", []) + ([f"Override note: {ov['note']}"] if ov.get("note") else [])}

    # ================================================================ tick
    def market_open(self, now: datetime) -> bool:
        return now.weekday() < 5 and MARKET_OPEN <= now.time() <= MARKET_CLOSE

    def tick(self) -> dict:
        now = now_ist()
        today = now.strftime("%Y-%m-%d")
        if not self.market_open(now):
            return {"status": "market closed"}
        if self._flag("holiday"):
            return {"status": "holiday"}
        self.catch_up()
        if not self._flag("premarket"):
            try:
                self.premarket()
            except Exception as e:  # trade on the previous plan rather than not at all
                if not read_json(self.paths.universe, {}):
                    raise
                log.exception("premarket failed (%s); trading with the previous plan and universe", e)
        plan = read_json(self.paths.plan, {})
        uni = read_json(self.paths.universe, {})
        icfg = self.settings["intraday"]
        p = self.params()

        intr_syms = [r["symbol"] for r in uni.get("intraday", [])]
        mis_syms = [pos["symbol"] for pos in self.broker.book_positions("intraday").values()]
        syms = list(dict.fromkeys(intr_syms + mis_syms))
        bars, metas = self.md.intraday(syms + ["^NSEI"], "NSE", icfg["interval"], "5d", now=now)
        nifty = bars.pop("^NSEI", None)
        if nifty is None or nifty.empty:
            # data outage, not a holiday: keep protecting open positions with live prices
            log.warning("no Nifty data from the feed; skipping new entries this cycle")
            events = self._guarded("intraday exits", lambda: self._manage_intraday({}, {
                s: m.get("regularMarketPrice") for s, m in metas.items() if m.get("regularMarketPrice")}, p, now))
            if now.time() >= parse_hhmm(icfg["squareoff"]):
                events += self._guarded("square-off", lambda: self._squareoff({}, "time square-off"))
            self.save()
            return {"status": "no data", "events": events}
        if nifty.index[-1].strftime("%Y-%m-%d") != today:
            # the feed works but has no bars for today: a market holiday once the open is well past
            if now.time() >= parse_hhmm("09:40") and not self.broker.book_positions("intraday"):
                log.warning("feed has no bars for %s: treating it as a market holiday", today)
                self._set_flag("holiday")
            return {"status": "no data yet"}
        frames = {s: ID.add_features(df) for s, df in bars.items() if df is not None and len(df) > 30}
        live = {s: m.get("regularMarketPrice") for s, m in metas.items() if m.get("regularMarketPrice")}
        for s, px in live.items():
            self.broker.mark(s, px)
        mkt = ID.market_state(nifty, live.get("^NSEI"))

        events: list[str] = []
        events += self._guarded("intraday exits", lambda: self._manage_intraday(frames, live, p, now))
        squareoff = now.time() >= parse_hhmm(icfg["squareoff"])
        if squareoff:
            events += self._guarded("square-off", lambda: self._squareoff(live, "time square-off"))
        else:
            events += self._guarded("intraday entries",
                                    lambda: self._enter_intraday(frames, live, p, plan, mkt, uni, now))
        events += self._guarded("long-term", lambda: self._longterm(plan, uni, now))
        self.agent_state["last_tick"] = now.isoformat(timespec="seconds")
        self.save()
        status = report.write_status(self.paths, self.broker, plan, events, now)
        return {"status": "ok", "events": events, "equity": status["equity"]}

    def _guarded(self, name: str, fn) -> list[str]:
        """Run one part of a cycle; an error there must not stop the others (or the square-off)."""
        try:
            return fn()
        except Exception as e:
            log.exception("%s failed", name)
            self.broker.save()
            return [f"ERROR in {name}: {type(e).__name__}: {e}"]

    def catch_up(self) -> None:
        """Settle a trading day whose end-of-day run never happened (e.g. skipped cron)."""
        last = (self.agent_state.get("last_tick") or "")[:10]
        today = now_ist().strftime("%Y-%m-%d")
        if last and last < today and self.agent_state.get("eod_day") != last and self.agent_state.get("eod") != last:
            log.warning("end-of-day for %s was missed; settling it now", last)
            self.eod(force=True, day=last)

    # ---------------------------------------------------------------- intraday
    def _manage_intraday(self, frames: dict, live: dict, p: dict, now: datetime) -> list[str]:
        ev = []
        for key, pos in list(self.broker.book_positions("intraday").items()):
            df = frames.get(pos["symbol"])
            last_checked = pd.Timestamp(pos.get("last_checked") or pos["entry_ts"])
            exit_ = None
            if df is not None:
                new = df[df.index >= last_checked]
                for ts, bar in new.iterrows():
                    exit_ = ID.manage_bar(pos, bar["open"], bar["high"], bar["low"], bar["close"], bar["atr"], p)
                    if exit_:
                        break
                    pos["last_checked"] = (ts + pd.Timedelta(minutes=5)).isoformat()
            px = live.get(pos["symbol"])
            if not exit_ and px:
                long = pos["qty"] > 0
                if (long and px <= pos["stop"]) or (not long and px >= pos["stop"]):
                    exit_ = (px, "stop (live)")
                elif (long and px >= pos["target"]) or (not long and px <= pos["target"]):
                    exit_ = (px, "target (live)")
            if exit_:
                px_exit, reason = exit_
                net = self.broker.close_position(key, px_exit, reason, exact_fill=self._slip_exit(px_exit, pos))
                self.agent_state.setdefault("stopped_today", {}).setdefault(now.strftime("%Y-%m-%d"), []).append(
                    pos["symbol"])
                ev.append(f"EXIT {pos['symbol']} {reason} @ {px_exit:.2f} net {net:+.0f}")
        return ev

    def _slip_exit(self, px: float, pos: dict) -> float:
        bps = self.settings["execution"]["slippage_bps_nse"] / 1e4
        return px * (1 - bps) if pos["qty"] > 0 else px * (1 + bps)

    def _squareoff(self, live: dict, reason: str) -> list[str]:
        ev = []
        for key, pos in list(self.broker.book_positions("intraday").items()):
            px = live.get(pos["symbol"])
            if not px:
                q = self.md.last_prices([pos["symbol"]], "NSE").get(pos["symbol"])
                px = q["price"] if q else self.broker.mark_price(pos)
            net = self.broker.close_position(key, px, reason)
            ev.append(f"SQUAREOFF {pos['symbol']} @ {px:.2f} net {net:+.0f}")
        return ev

    def _intraday_day_pnl(self, today: str) -> float:
        start = self.agent_state.get("day_start", {})
        if start.get("date") != today:
            self.agent_state["day_start"] = {"date": today, "intraday_realized":
                                             self.broker.state["realized"].get("intraday", 0.0),
                                             "equity": self.broker.equity()}
            start = self.agent_state["day_start"]
        realized = self.broker.state["realized"].get("intraday", 0.0) - start["intraday_realized"]
        unreal = sum(self.broker.unrealized(p) for p in self.broker.book_positions("intraday").values())
        return realized + unreal

    def _enter_intraday(self, frames: dict, live: dict, p: dict, plan: dict, mkt: dict, uni: dict,
                        now: datetime) -> list[str]:
        icfg = self.settings["intraday"]
        today = now.strftime("%Y-%m-%d")
        t = now.time()
        if not (parse_hhmm(icfg["entry_start"]) <= t <= parse_hhmm(icfg["entry_end"])):
            return []
        equity = self.broker.equity()
        day_pnl = self._intraday_day_pnl(today)
        if day_pnl <= -icfg["daily_loss_limit"] * equity:
            return ["intraday daily loss limit reached: no new entries"]
        if day_pnl >= icfg["daily_profit_lock"] * equity:
            return ["intraday profit lock reached: no new entries"]
        open_pos = self.broker.book_positions("intraday")
        traded = self.agent_state.setdefault("traded_today", {})
        traded = {today: traded.get(today, [])}
        self.agent_state["traded_today"] = traded
        if len(traded[today]) >= icfg["max_trades_per_day"]:
            return []
        slots = icfg["max_positions"] - len(open_pos)
        if slots <= 0:
            return []
        news = (read_json(self.paths.research / f"{today}.json", {}) or {}).get("stock_news", {})
        bias = float(plan.get("intraday_bias", 0.0))
        signals = []
        for r in uni.get("intraday", []):
            s = r["symbol"]
            if s in traded[today] or f"MIS:{s}" in open_pos or s not in frames or s not in live:
                continue
            sig = ID.live_signal(s, frames[s], live[s], p, icfg, mkt, bias,
                                 0.3 * news.get(s, {}).get("sentiment", 0.0))
            if sig:
                signals.append(sig)
        signals.sort(key=lambda x: x.score, reverse=True)
        ev = []
        risk_mult = float(plan.get("risk_multiplier", 1.0))
        # capital the intraday book may use: its allocation, plus idle cash once the long-term book is invested
        lt_target = equity * float(plan.get("longterm_fraction", 0.55))
        lt_used = self.broker.book_capital_used("longterm")
        reserved_lt = max(0.0, lt_target - lt_used) if not self._flag("lt_rebalanced") else 0.0
        buffer = equity * self.settings["allocation"]["cash_buffer"]
        # diversification: at most max_trades_per_sector intraday entries per sector per day
        sector_of = {r["symbol"]: r.get("sector") or "" for r in uni.get("intraday", [])}
        sector_cap = int(icfg.get("max_trades_per_sector", 0) or 0)
        per_sector: dict[str, int] = {}
        for sym in traded[today]:
            sec = sector_of.get(sym, "")
            per_sector[sec] = per_sector.get(sec, 0) + 1
        opened = 0
        for sig in signals:
            if opened >= slots or len(traded[today]) >= icfg["max_trades_per_day"]:
                break
            sec = sector_of.get(sig.symbol, "")
            if sector_cap and sec and per_sector.get(sec, 0) >= sector_cap:
                continue
            margin_avail = self.broker.cash - reserved_lt - buffer
            if margin_avail <= 0:
                ev.append("intraday: no free margin")
                break
            buying_power = margin_avail * icfg["leverage"]
            risk_rs = equity * icfg["risk_per_trade"] * risk_mult
            qty = int(min(risk_rs / sig.risk, buying_power * icfg["max_position_fraction"] / sig.entry,
                          buying_power / sig.entry))
            if qty < 1:
                continue
            quotes = {"NSE": {"price": sig.entry, "volume": 1e12}}
            if self._bse_ok(uni, sig.symbol):
                quotes["BSE"] = self.md.last_prices([sig.symbol], "BSE").get(sig.symbol)
            try:
                exch, ref = self.broker.route(sig.symbol, "BUY" if sig.direction == "LONG" else "SELL", qty, "MIS",
                                              quotes)
                shift = ref - sig.entry
                self.broker.open_position("intraday", sig.symbol, exch, sig.direction, qty, ref, sig.reason, {
                    "stop": sig.stop + shift, "target": sig.target + shift, "risk": sig.risk,
                    "signal_bar": sig.bar_time, "score": round(sig.score, 2),
                    "last_checked": pd.Timestamp(now).ceil("5min").isoformat()})
            except (InsufficientFunds, ValueError) as e:
                ev.append(f"skip {sig.symbol}: {e}")
                continue
            traded[today].append(sig.symbol)
            per_sector[sec] = per_sector.get(sec, 0) + 1
            opened += 1
            ev.append(f"ENTRY {sig.direction} {qty} {sig.symbol} @ {ref:.2f} on {exch} stop {sig.stop + shift:.2f} "
                      f"target {sig.target + shift:.2f} ({sig.reason})")
        return ev

    @staticmethod
    def _bse_ok(uni: dict, symbol: str) -> bool:
        for r in uni.get("intraday", []) + uni.get("longterm", []):
            if r["symbol"] == symbol:
                return bool(r.get("bse"))
        return False

    # ---------------------------------------------------------------- long-term
    def _longterm(self, plan: dict, uni: dict, now: datetime) -> list[str]:
        lcfg = self.settings["longterm"]
        ev = []
        held = self.broker.book_positions("longterm")
        if held:
            px = self.md.last_prices([p["symbol"] for p in held.values()], "NSE")
            for key, pos in list(held.items()):
                q = px.get(pos["symbol"])
                if not q:
                    continue
                self.broker.mark(pos["symbol"], q["price"])
                why = LT.stop_hit(pos, q["price"], lcfg)
                if why:
                    ev += self._lt_sell(key, pos, None, why)
        if now.time() >= parse_hhmm(lcfg["rebalance_time"]) and not self._flag("lt_rebalanced"):
            ev += self._lt_rebalance(plan, uni, now)
            self._set_flag("lt_rebalanced")
        return ev

    def _lt_quotes(self, symbol: str, uni: dict) -> dict:
        q = {"NSE": self.md.last_prices([symbol], "NSE").get(symbol)}
        if self._bse_ok(uni, symbol):
            q["BSE"] = self.md.last_prices([symbol], "BSE").get(symbol)
        return {k: v for k, v in q.items() if v}

    def _lt_sell(self, key: str, pos: dict, qty: int | None, reason: str, uni: dict | None = None) -> list[str]:
        quotes = self._lt_quotes(pos["symbol"], uni or {})
        if not quotes:
            return []
        n = qty or pos["qty"]
        exch, ref = self.broker.route(pos["symbol"], "SELL", n, "CNC", quotes)
        net = self.broker.close_position(key, ref, reason, exchange=exch, qty=qty)
        return [f"LT SELL {n} {pos['symbol']} @ {ref:.2f} on {exch} ({reason}) net {net:+.0f}"]

    def _lt_rebalance(self, plan: dict, uni: dict, now: datetime) -> list[str]:
        lcfg = self.settings["longterm"]
        ev = []
        equity = self.broker.equity()
        capital = equity * float(plan.get("longterm_fraction", 0.55))
        ranked = uni.get("longterm", [])
        held = self.broker.book_positions("longterm")
        held_syms = {p["symbol"] for p in held.values()}
        today = now.strftime("%Y-%m-%d")
        version = lcfg.get("strategy_version", 1)
        last_full = self.agent_state.get("lt_last_full") if self.agent_state.get("lt_version") == version else None
        # full rebalance on the first trading day of the month (or weekly), on an empty book, on the day new
        # capital arrives, and once after a rule change. Other days only act on the research avoid-list.
        full = LT.full_rebalance_due(today, last_full, bool(held), self.broker.deposits_on(today) > 0, lcfg,
                                     now.weekday())
        market_ok = not lcfg.get("market_filter", False) or plan.get("nifty_above_200dma", True)
        if not market_ok and not held:
            return ["LT: Nifty below its 200-day average, long-term book stays in cash"]
        targets = LT.target_portfolio(ranked, capital, lcfg, held_syms) if market_ok else {}
        if full:
            self.agent_state["lt_last_full"], self.agent_state["lt_version"] = today, version
        avoid = set(self.overrides().get("avoid", []))
        by_sym = {r["symbol"]: r for r in ranked}
        # 1) exits: holdings no longer in the target set (full days), or flagged by research (any day)
        for key, pos in list(held.items()):
            if not full and pos["symbol"] not in avoid:
                continue
            if pos["symbol"] not in targets or pos["symbol"] in avoid:
                rank = next((i for i, r in enumerate(ranked) if r["symbol"] == pos["symbol"]), None)
                why = ("research avoid-list" if pos["symbol"] in avoid else "market below 200-DMA" if not market_ok
                       else "dropped from ranking" if rank is None else f"rank {rank + 1} / trend check")
                ev += self._lt_sell(key, pos, None, f"rebalance exit: {why}", uni)
        if not full:
            return ev
        # 2) trims (full rebalance only, and only when meaningfully overweight)
        for key, pos in list(self.broker.book_positions("longterm").items()):
            tgt = targets.get(pos["symbol"])
            if tgt is None:
                continue
            val = self.broker.mark_price(pos) * pos["qty"]
            if full and val > tgt * 1.35 and val - tgt >= lcfg["min_trade_value"]:
                q = int((val - tgt) / self.broker.mark_price(pos))
                if q >= 1:
                    ev += self._lt_sell(key, pos, q, "rebalance trim", uni)
        # 3) buys / top-ups
        buffer = equity * self.settings["allocation"]["cash_buffer"]
        for sym, tgt in sorted(targets.items(), key=lambda kv: -by_sym.get(kv[0], {}).get("score", 0)):
            key = f"CNC:{sym}"
            pos = self.broker.positions.get(key)
            cur = self.broker.mark_price(pos) * pos["qty"] if pos else 0.0
            gap = tgt - cur
            if pos and not (full and gap > 0.35 * tgt):
                continue
            if gap < lcfg["min_trade_value"]:
                continue
            quotes = self._lt_quotes(sym, uni)
            if not quotes:
                continue
            nse_px = quotes.get("NSE", next(iter(quotes.values())))["price"]
            spend = min(gap, self.broker.cash - buffer)
            qty = int(spend / (nse_px * 1.003))
            if qty < 1:
                continue
            try:
                exch, ref = self.broker.route(sym, "BUY", qty, "CNC", quotes)
                r = by_sym.get(sym, {})
                meta = {"atr": r.get("atr_daily"), "score": r.get("score"), "sector": r.get("sector")}
                if not pos:
                    meta["highest_close"] = ref
                    meta["entry_date"] = now.strftime("%Y-%m-%d")
                self.broker.open_position("longterm", sym, exch, "LONG", qty, ref,
                                          "rebalance buy" if not pos else "rebalance top-up", meta)
                ev.append(f"LT BUY {qty} {sym} @ {ref:.2f} on {exch} (target INR {tgt:,.0f})")
            except (InsufficientFunds, ValueError) as e:
                ev.append(f"LT skip {sym}: {e}")
        return ev

    # ================================================================ end of day
    def eod(self, force: bool = False, day: str | None = None) -> dict:
        """End of day. `day` (YYYY-MM-DD) settles an earlier session whose EOD run was missed."""
        now = now_ist()
        catch_up = day is not None
        today = day or now.strftime("%Y-%m-%d")
        if self._flag("eod", today) and not force:
            return {"status": "already done"}
        if not catch_up and (now.weekday() >= 5 or self._flag("holiday")):
            return {"status": "no trading today"}
        ev = []
        # any MIS still open would be auto-squared-off by the broker at ~15:20
        mis = self.broker.book_positions("intraday")
        if mis:
            if catch_up:
                daily = self.md.daily([p["symbol"] for p in mis.values()], "NSE", "1y", use_cache=False)
                px = {s: float(df[df.index.strftime("%Y-%m-%d") <= today]["close"].iloc[-1])
                      for s, df in daily.items() if len(df[df.index.strftime("%Y-%m-%d") <= today])}
            else:
                px = {s: q["price"] for s, q in
                      self.md.last_prices([p["symbol"] for p in mis.values()], "NSE").items()}
            ev += self._squareoff(px, "broker auto square-off")
        held = self.broker.book_positions("longterm")
        if held:
            daily = self.md.daily([p["symbol"] for p in held.values()], "NSE", "1y", use_cache=False)
            for pos in held.values():
                df = daily.get(pos["symbol"])
                if df is None:
                    continue
                df = df[df.index.strftime("%Y-%m-%d") <= today]
                if df.empty:
                    continue
                close = float(df["close"].iloc[-1])
                self.broker.mark(pos["symbol"], close)
                pos["highest_close"] = max(pos.get("highest_close", pos["avg"]), close)
        lt_unreal = sum(self.broker.unrealized(p) for p in self.broker.book_positions("longterm").values())
        row = self.broker.record_equity(datetime.fromisoformat(today), {
            "longterm_total": round(self.broker.state["realized"].get("longterm", 0.0) + lt_unreal, 2)})
        self.agent_state.pop("traded_today", None)
        self.agent_state.pop("stopped_today", None)
        self.agent_state["eod"] = today
        self.agent_state["eod_day"] = today
        self.save()
        plan = read_json(self.paths.plan, {})
        report.write_daily(self.paths, self.broker, plan, today, ev)
        report.write_dashboard(self.paths, self.broker, self.settings)
        return {"status": "ok", "equity": row["equity"], "events": ev}

    # ================================================================ daemon
    def run(self, interval_sec: int = 120) -> None:
        """Long-running loop: premarket at 08:45, ticks during market hours, EOD after close."""
        log.info("agent daemon started (tick every %ss)", interval_sec)
        while True:
            now = now_ist()
            try:
                if now.weekday() < 5:
                    if now.time() >= parse_hhmm("08:45") and not self._flag("premarket"):
                        self.premarket()
                    if self.market_open(now):
                        res = self.tick()
                        for e in res.get("events", []):
                            log.info(e)
                    elif now.time() > MARKET_CLOSE and not self._flag("eod"):
                        self.eod()
            except Exception:
                log.exception("agent loop error")
            _time.sleep(interval_sec if self.market_open(now_ist()) else 300)
            self.agent_state = read_json(self.paths.agent, self.agent_state)

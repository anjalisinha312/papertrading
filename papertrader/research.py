"""Daily market research: global cues, Indian market regime, breadth, sector strength, news.

The output (a plain dict) drives capital allocation, risk sizing, directional bias
for intraday trading and sector/news tilts for stock selection.
"""
from __future__ import annotations

import html
import logging
import math
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

from .config import IST, now_ist
from .data import MarketData
from .indicators import annual_vol, ema, pct_change_n, sma

log = logging.getLogger(__name__)

GLOBAL = {
    "^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^DJI": "Dow Jones", "^N225": "Nikkei 225", "^HSI": "Hang Seng",
    "^FTSE": "FTSE 100", "BZ=F": "Brent crude", "GC=F": "Gold", "INR=X": "USD/INR", "^TNX": "US 10Y yield",
    "DX-Y.NYB": "Dollar index",
}
INDIA = {"^NSEI": "Nifty 50", "^BSESN": "Sensex", "^NSEBANK": "Bank Nifty", "^CNXIT": "Nifty IT",
         "^NSMIDCP": "Nifty Next 50", "^INDIAVIX": "India VIX"}

POS_WORDS = {
    "surge", "surges", "soar", "soars", "rally", "rallies", "jump", "jumps", "gain", "gains", "rise", "rises",
    "record", "high", "beat", "beats", "upgrade", "upgrades", "buy", "outperform", "bullish", "profit", "growth",
    "strong", "order", "orders", "wins", "win", "contract", "approval", "approved", "expansion", "dividend",
    "bonus", "buyback", "acquire", "acquisition", "stake", "robust", "positive", "boost", "boosts", "upside",
    "target", "raises", "raised", "inflows", "breakout", "multibagger", "recovery", "rebound", "launch",
}
NEG_WORDS = {
    "fall", "falls", "slump", "slumps", "plunge", "plunges", "crash", "drop", "drops", "decline", "declines",
    "loss", "losses", "miss", "misses", "downgrade", "downgrades", "sell", "underperform", "bearish", "weak",
    "probe", "raid", "fraud", "penalty", "fine", "ban", "default", "resigns", "resignation", "lawsuit",
    "concern", "concerns", "pressure", "cut", "cuts", "slowdown", "outflows", "warning", "negative", "tumble",
    "tumbles", "sebi notice", "pledge", "downside", "lower", "slips", "slip", "sinks", "sink", "investigation",
}


def headline_score(text: str) -> float:
    t = text.lower()
    words = re.findall(r"[a-z]+", t)
    pos = sum(w in POS_WORDS for w in words)
    neg = sum(w in NEG_WORDS for w in words) + sum(p in t for p in ("sebi notice", "target cut", "price cut"))
    if pos == neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


class NewsClient:
    URL = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

    def __init__(self, timeout: float = 12):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) papertrader-research/1.0"
        self.timeout = timeout

    def search(self, query: str, lookback_hours: int = 48, limit: int = 15) -> list[dict]:
        try:
            r = self.s.get(self.URL.format(q=quote_plus(query)), timeout=self.timeout)
            if r.status_code != 200:
                return []
            root = ET.fromstring(r.content)
        except (requests.RequestException, ET.ParseError):
            return []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        items = []
        for it in root.iter("item"):
            title = html.unescape(it.findtext("title") or "")
            try:
                pub = parsedate_to_datetime(it.findtext("pubDate") or "")
            except (TypeError, ValueError):
                continue
            if pub < cutoff:
                continue
            src = it.find("source")
            items.append({"title": title, "published": pub.astimezone(IST).isoformat(timespec="minutes"),
                          "source": src.text if src is not None else "", "link": it.findtext("link") or "",
                          "score": headline_score(title)})
            if len(items) >= limit:
                break
        return items


def _chg(df: pd.DataFrame | None, n: int) -> float | None:
    if df is None or len(df) <= n:
        return None
    return round(100 * pct_change_n(df["close"], n), 2)


class Researcher:
    def __init__(self, md: MarketData, settings: dict):
        self.md = md
        self.cfg = settings["research"]
        self.news = NewsClient()

    # ------------------------------------------------------------------ pieces
    def market_snapshot(self) -> dict:
        syms = list(GLOBAL) + list(INDIA)
        frames = self.md.daily(syms, range_="1y")
        india = self.md.completed_daily({k: v for k, v in frames.items() if k in INDIA})
        frames.update(india)
        snap = {}
        for s in syms:
            df = frames.get(s)
            if df is None:
                continue
            snap[s] = {"name": GLOBAL.get(s) or INDIA.get(s), "last": round(float(df["close"].iloc[-1]), 2),
                       "date": df.index[-1].strftime("%Y-%m-%d"), "chg_1d": _chg(df, 1), "chg_5d": _chg(df, 5),
                       "chg_1m": _chg(df, 21)}
        return {"quotes": snap, "frames": frames}

    @staticmethod
    def index_regime(nifty: pd.DataFrame, vix: pd.DataFrame | None) -> dict:
        c = nifty["close"]
        e20, e50, s200 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1], sma(c, 200).iloc[-1]
        last = c.iloc[-1]
        slope20 = float(ema(c, 20).iloc[-1] / ema(c, 20).iloc[-6] - 1)
        score = 0.0
        score += 1.0 if last > e20 else -1.0
        score += 1.0 if last > e50 else -1.0
        score += 1.0 if (not math.isnan(s200) and last > s200) else -1.0
        score += 1.0 if e20 > e50 else -1.0
        score += float(np.clip(slope20 / 0.01, -1, 1))
        vix_last = vix_chg = None
        if vix is not None and len(vix) > 6:
            vix_last = float(vix["close"].iloc[-1])
            vix_chg = float(vix["close"].iloc[-1] / vix["close"].iloc[-6] - 1)
            if vix_last > 22:
                score -= 1.5
            elif vix_last > 18:
                score -= 0.5
            elif vix_last < 13:
                score += 0.5
            if vix_chg > 0.20:
                score -= 1.0
        return {"trend_score": round(score, 2), "nifty": round(float(last), 2), "ema20": round(float(e20), 2),
                "ema50": round(float(e50), 2), "sma200": None if math.isnan(s200) else round(float(s200), 2),
                "slope20_5d_pct": round(100 * slope20, 2), "vix": vix_last and round(vix_last, 2),
                "vix_5d_chg_pct": vix_chg is not None and round(100 * vix_chg, 1) or None,
                "realized_vol_20d": round(100 * annual_vol(c, 20), 1)}

    @staticmethod
    def breadth(daily: dict[str, pd.DataFrame]) -> dict:
        above50 = above200 = adv = dec = n = highs = 0
        for df in daily.values():
            c = df["close"]
            if len(c) < 60:
                continue
            n += 1
            above50 += c.iloc[-1] > sma(c, 50).iloc[-1]
            if len(c) >= 200:
                above200 += c.iloc[-1] > sma(c, 200).iloc[-1]
            adv += c.iloc[-1] > c.iloc[-2]
            dec += c.iloc[-1] < c.iloc[-2]
            highs += c.iloc[-1] >= c.iloc[-252:].max() * 0.98
        if not n:
            return {}
        return {"stocks": n, "pct_above_50dma": round(100 * above50 / n, 1),
                "pct_above_200dma": round(100 * above200 / n, 1), "advances": int(adv), "declines": int(dec),
                "ad_ratio": round(adv / max(dec, 1), 2), "near_52w_high": int(highs)}

    @staticmethod
    def sector_strength(daily: dict[str, pd.DataFrame], sectors: dict[str, str], nifty: pd.DataFrame) -> dict:
        n1m, n3m = pct_change_n(nifty["close"], 21), pct_change_n(nifty["close"], 63)
        rows: dict[str, list] = {}
        for s, df in daily.items():
            sec = sectors.get(s)
            if not sec or len(df) < 70:
                continue
            rows.setdefault(sec, []).append((pct_change_n(df["close"], 21) - n1m, pct_change_n(df["close"], 63) - n3m,
                                             pct_change_n(df["close"], 5)))
        out = {}
        for sec, vals in rows.items():
            a = np.array(vals)
            rs1, rs3, r5 = np.nanmedian(a[:, 0]), np.nanmedian(a[:, 1]), np.nanmedian(a[:, 2])
            out[sec] = {"rs_1m": round(100 * rs1, 2), "rs_3m": round(100 * rs3, 2), "ret_5d": round(100 * r5, 2),
                        "score": round(float(0.6 * rs1 / 0.03 + 0.4 * rs3 / 0.06), 2), "members": len(vals)}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["score"]))

    def news_sentiment(self, symbols: list[str], names: dict[str, str]) -> tuple[dict, list[dict]]:
        if not self.cfg.get("news_enabled", True):
            return {}, []
        hours = int(self.cfg.get("news_lookback_hours", 48))
        market_q = ["Sensex Nifty today", "Indian stock market outlook", "FII DII flows India",
                    "RBI policy markets", "NSE stocks to watch"]
        stock_q = {s: f'"{names.get(s, s)}" share' for s in symbols[: int(self.cfg.get("news_max_stocks", 70))]}
        with ThreadPoolExecutor(max_workers=6) as ex:
            market = list(ex.map(lambda q: self.news.search(q, hours, 10), market_q))
            stock = dict(zip(stock_q, ex.map(lambda q: self.news.search(q, hours, 8), stock_q.values())))
        headlines = []
        seen = set()
        for items in market:
            for it in items:
                if it["title"] not in seen:
                    seen.add(it["title"])
                    headlines.append(it)
        per_stock = {}
        for s, items in stock.items():
            if not items:
                continue
            sc = [it["score"] for it in items]
            per_stock[s] = {"buzz": len(items), "sentiment": round(float(np.mean(sc)), 3),
                            "headlines": [it["title"] for it in items[:3]]}
        headlines.sort(key=lambda it: it["published"], reverse=True)
        return per_stock, headlines[:25]

    # ------------------------------------------------------------------ main
    def run(self, daily: dict[str, pd.DataFrame], sectors: dict[str, str], names: dict[str, str],
            news_symbols: list[str], settings: dict) -> dict:
        snap = self.market_snapshot()
        frames = snap.pop("frames")
        nifty = frames.get("^NSEI")
        if nifty is None:
            raise RuntimeError("could not fetch Nifty 50 data")
        regime = self.index_regime(nifty, frames.get("^INDIAVIX"))
        br = self.breadth(daily)
        sectors_rs = self.sector_strength(daily, sectors, nifty)
        stock_news, headlines = self.news_sentiment(news_symbols, names)
        market_news = float(np.mean([h["score"] for h in headlines])) if headlines else 0.0

        # global overnight cue: US close + Asia this morning
        q = snap["quotes"]
        glob = np.nanmean([v for v in (q.get("^GSPC", {}).get("chg_1d"), q.get("^IXIC", {}).get("chg_1d"),
                                       q.get("^N225", {}).get("chg_1d"), q.get("^HSI", {}).get("chg_1d"))
                           if v is not None] or [0.0])
        crude = q.get("BZ=F", {}).get("chg_5d") or 0.0
        inr = q.get("INR=X", {}).get("chg_5d") or 0.0

        score = regime["trend_score"]
        if br:
            score += (br["pct_above_50dma"] - 50) / 20  # +-2.5
        score += float(np.clip(glob / 1.0, -1, 1))
        score += float(np.clip(market_news * 2, -0.5, 0.5))
        score -= 0.5 if crude > 6 else 0.0
        score -= 0.5 if inr > 1.0 else 0.0

        if score >= 4.5:
            label, risk_mult, lt_tilt, bias = "strong_risk_on", 1.15, 0.10, 0.6
        elif score >= 1.5:
            label, risk_mult, lt_tilt, bias = "risk_on", 1.0, 0.05, 0.3
        elif score > -1.5:
            label, risk_mult, lt_tilt, bias = "neutral", 0.85, 0.0, 0.0
        elif score > -4.0:
            label, risk_mult, lt_tilt, bias = "risk_off", 0.65, -0.15, -0.3
        else:
            label, risk_mult, lt_tilt, bias = "strong_risk_off", 0.5, -0.25, -0.6

        notes = self._notes(label, regime, br, sectors_rs, q, glob)
        return {
            "date": now_ist().strftime("%Y-%m-%d"),
            "generated_at": now_ist().isoformat(timespec="seconds"),
            "regime": {"label": label, "score": round(float(score), 2), "risk_multiplier": risk_mult,
                       "longterm_tilt": lt_tilt, "intraday_bias": bias, **regime},
            "global_cue_pct": round(float(glob), 2), "market_news_sentiment": round(market_news, 3),
            "breadth": br, "sectors": sectors_rs, "quotes": q, "stock_news": stock_news,
            "headlines": headlines, "notes": notes,
        }

    @staticmethod
    def _notes(label, regime, br, sectors, q, glob) -> list[str]:
        n = [f"Regime: {label.replace('_', ' ')} (Nifty {regime['nifty']}, 20-EMA {regime['ema20']}, "
             f"50-EMA {regime['ema50']}, 200-SMA {regime['sma200']})."]
        if regime.get("vix"):
            n.append(f"India VIX {regime['vix']} ({regime['vix_5d_chg_pct']}% over 5 days).")
        if br:
            n.append(f"Breadth: {br['pct_above_50dma']}% of tracked stocks above 50-DMA, "
                     f"A/D {br['advances']}/{br['declines']}, {br['near_52w_high']} near 52-week highs.")
        n.append(f"Global cue (US + Asia last session): {glob:+.2f}%.")
        if sectors:
            lead = list(sectors)[:3]
            lag = list(sectors)[-3:]
            n.append("Leading sectors (relative strength): " + ", ".join(lead) + ". Lagging: " + ", ".join(lag) + ".")
        for s in ("BZ=F", "INR=X", "^TNX"):
            if s in q and q[s].get("chg_5d") is not None:
                n.append(f"{q[s]['name']}: {q[s]['last']} ({q[s]['chg_5d']:+.2f}% 5d).")
        return n

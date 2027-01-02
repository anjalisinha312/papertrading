# NSE + BSE paper-trading agent

An autonomous **paper**-trading agent for Indian equities. It trades two books from
₹5,00,000 of capital (₹1L at the start, ₹4L added on Dec 4):

| Book | Product | Universe | Style |
|---|---|---|---|
| **Intraday** | MIS (5x margin, longs and shorts, flat by 15:12) | 50 names, refreshed daily | Opening-range breakout or VWAP-trend pullback (the tuner picks the mode and parameters) |
| **Long-term** | CNC (delivery) | 50 names, refreshed daily | Risk-adjusted momentum, up to 15 holdings, monthly rebalance, cash when Nifty < 200-DMA, 25% catastrophe stop |

Every order is **smart-routed to NSE or BSE**: it goes to whichever exchange gives the better price after
slippage and exchange charges, provided the BSE order book is liquid enough. Fills include the full
Indian charge schedule: brokerage, STT, exchange transaction charges, SEBI fee, stamp duty, GST and
DP charges.

> Paper trading only. No broker is connected and no real orders are placed.

## What happens every trading day

```
08:30 IST  premarket
           ├─ research: global cues (S&P, Nasdaq, Nikkei, Hang Seng, Brent, USD/INR, US10Y),
           │            Nifty/Sensex/Bank Nifty trend, India VIX, breadth of ~210 stocks,
           │            sector relative strength, Google-News headlines + sentiment per stock
           ├─ regime  : strong_risk_on … strong_risk_off -> risk multiplier, long/short bias,
           │            capital split between the books
           ├─ universe: re-rank the seed pool -> top 50 intraday + top 50 long-term (BSE availability checked)
           ├─ tuner   : walk-forward test of intraday rules on ~55 days of 5-min bars, with costs;
           │            new parameters are adopted only if they also win out-of-sample, and weak
           │            out-of-sample edge cuts intraday risk and moves capital to the long-term book
           └─ writes research/<date>.md and state/plan.json
09:15-15:30 tick every 5 min (or every --interval seconds in daemon mode)
           ├─ manage open intraday trades bar-by-bar (stop / target; optional breakeven + ATR trail)
           ├─ new intraday entries 09:30-11:30 (ranked by volume, VWAP distance, relative strength,
           │  regime bias, news), daily loss limit 2%, profit lock 3.5%
           ├─ long-term: 25% catastrophe stop every tick; at 09:45 a full rebalance on the first trading day of the month
           │  (other days only sell names on the research avoid-list; Nifty below its 200-DMA -> cash)
           └─ 15:12 square off all intraday positions
15:35 IST  eod: mark to market, equity curve, reports/daily/<date>.md, reports/DASHBOARD.md
```

"Use the capital as needed": until the long-term book has rebalanced, the agent holds back the cash
that book needs. After that, any cash the long-term book leaves unused is free intraday margin.

## Running it

### Option A: GitHub Actions (hands-off, already configured)

`.github/workflows/paper-trading.yml` runs the agent every 5 minutes from 08:30 to 16:00 IST,
Monday–Friday. GitHub's cron is best-effort and can skip runs entirely, so the main driver is a
`session` run (Actions → paper-trading → Run workflow → `session`): one job that ticks every 5 minutes
for up to ~5h50m or until 16:05 IST, committing state after each tick. A Claude scheduled task starts a
session every hour when none is running; the 5-minute cron stays as a backup. All state (portfolio, order and trade journals, research notes,
reports) is committed to a separate **`trading-data`** branch. The live scoreboard is
`reports/DASHBOARD.md` on that branch.

1. Merge this code into `main`. GitHub only runs scheduled workflows from the default branch.
2. Make sure Actions are enabled: repo **Settings → Actions → General**, with "Read and write
   permissions" for `GITHUB_TOKEN`.
3. Optionally start it right away: **Actions → paper-trading → Run workflow** (`premarket`, then `auto`).

Safety nets: if the morning research fails, the agent keeps trading on the previous day's plan; a feed
outage never gets mistaken for a holiday; each part of a cycle (exits, entries, long-term, square-off) is
isolated so one error can't block the others; and if every end-of-day run is skipped, the next run
squares off leftover intraday positions at that day's close and writes the missing equity row. A second
workflow, `tests`, runs the test suite (including validation of `config/overrides.json`) on every pull
request.

Caveats: GitHub's cron is best-effort and runs are often 5–15 minutes late. The agent replays the
5-minute bars it missed, so stops and targets hit between runs are still filled at the right levels,
but entries are less timely. The repository is public, so the trading journal will be public too.

### Option B: your own machine or a small VPS (most timely)

```bash
pip install -r requirements.txt
python -m papertrader run --interval 60     # daemon: premarket, ticks, eod, every trading day
```

Or from cron (for example `*/2 8-16 * * 1-5` in IST): `python -m papertrader auto`.

### Other commands

```bash
python -m papertrader premarket [--force] [--no-tune]
python -m papertrader tick
python -m papertrader eod
python -m papertrader tune        # re-run the intraday walk-forward tuner now
python -m papertrader status
python -m papertrader reset --yes # wipe runtime state, e.g. to start a new month
python -m pytest -q               # tests, including an offline simulated trading day
```

State lives in `$PAPERTRADER_HOME` (default `./runtime`).

## Steering the agent (discretionary research)

`config/overrides.json` is merged into every daily plan:

```json
{"avoid": ["YESBANK"], "add_symbols": ["NEWLISTING"], "sector_tilt": {"Banks": 0.3, "IT": -0.3},
 "stock_tilt": {"TRENT": 0.3, "PAYTM": -0.3},
 "risk_multiplier": 0.8, "longterm_tilt": 0.05, "intraday_bias": 0.0,
 "note": "RBI policy Friday: trim risk", "expires": "2026-12-31"}
```

`stock_tilt` is research's per-stock view: it moves a named stock up (+) or down (-) by at most 0.5 in
both the intraday watchlist and the long-term ranking (about half a standard deviation of the score),
so a stock with strong news or a big order can enter the picks. It cannot bypass the risk limits.

Edit it by hand, or let a daily Claude research session update it through a PR. Merging a change to
this file into `main` re-runs the day's plan right away (`premarket --force`), so a research
PR merged after 08:30 IST still applies to that day's trading. All limits,
allocation bounds, costs and strategy defaults are in `config/settings.toml`. The candidate pool
(~210 large and mid caps plus ETFs such as NIFTYBEES and GOLDBEES) is in `config/universe_seed.csv`.

Which stocks get traded is re-ranked every morning: the intraday watchlist from liquidity, daily range,
volume surge, 5-day move and news; the long-term ranking from 3/6/12-month momentum over volatility,
distance to the 52-week high, sector strength and news. The long-term book acts on its ranking on the
first trading day of each month and keeps a holding until it falls out of the top 30. A Jan 2027 check
(9-year backtest, 215 stocks, delivery charges) found swapping faster cost more than it gained:

| Long-term rule | CAGR | Max drawdown | Sharpe | Trades/yr |
|---|---:|---:|---:|---:|
| Monthly, keep until rank 30 (current) | 19.9% | -24% | 1.26 | 93 |
| Monthly, keep until rank 25 | 19.3% | -27% | 1.21 | 105 |
| Monthly, keep until rank 20 | 18.0% | -29% | 1.15 | 119 |
| Monthly, keep until rank 15 | 17.2% | -31% | 1.09 | 132 |
| Weekly, keep until rank 30 | 16.2% | -41% | 1.07 | 162 |
| Weekly, keep until rank 15 | 15.7% | -45% | 1.02 | 289 |

## Code map

```
papertrader/
  data.py          Yahoo Finance chart API client (NSE .NS / BSE .BO), daily cache, completed-bar logic
  research.py      global cues, regime, breadth, sector strength, Google-News sentiment
  universe.py      features + scoring -> 50 intraday / 50 long-term names
  strategies/
    intraday.py    ORB + VWAP-pullback signals and bar-by-bar trade management (shared with backtests)
    longterm.py    target portfolio (inverse-vol weights, sector cap, rank hysteresis) and stops
  tuner.py         walk-forward parameter search with full costs; sets the intraday edge scale
  broker.py        paper broker: cash/margin accounting, NSE/BSE routing, order and trade journals
  costs.py         brokerage, STT, exchange, SEBI, stamp duty, GST, DP charges
  agent.py         premarket / tick / eod orchestration, risk limits, capital allocation
  report.py        research notes, daily reports, dashboard
```

## Limits to keep in mind

* **No strategy can promise a monthly profit.** The agent maximises expected profit under explicit
  risk limits: 0.75% of equity risked per intraday trade, 2% daily intraday loss limit, 10% hard stop
  per holding, sector and position caps. It also adapts: risk and capital move away from what isn't
  working.
* On the first tuning run (2 Dec 2026), no intraday rule set was profitable out-of-sample after
  charges on the last ~55 days (best profit factor ≈ 0.84 in validation). The agent therefore
  started with intraday risk at 25% and most capital in the long-term book. It re-tests daily and
  scales intraday back up when the edge returns.
* Data is Yahoo Finance's free feed. It is close to real-time for NSE/BSE but not tick-level. Fills
  are simulated at the last price ± slippage (3 bps NSE, 6 bps BSE). Real fills, especially at the
  open and on fast moves, can be worse.
* The candidate pool is today's large and mid caps, so any backtest on it has survivorship bias.

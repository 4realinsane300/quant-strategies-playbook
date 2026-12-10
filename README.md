<p align="center"><img src="assets/banner.png" alt="Quant Strategies Playbook" width="100%"></p>

<p align="center">
<a href="https://github.com/4realinsane300/quant-strategies-playbook/actions/workflows/tests.yml"><img src="https://github.com/4realinsane300/quant-strategies-playbook/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
<img src="https://img.shields.io/badge/strategies-30-7c5cff" alt="30 strategies">
<img src="https://img.shields.io/badge/tests-97%20passing-2e9b57" alt="97 tests">
<img src="https://img.shields.io/badge/python-3.10%2B-3b7be8" alt="Python 3.10+">
<img src="https://img.shields.io/badge/dependencies-numpy%20only-d99a0c" alt="numpy only">
<img src="https://img.shields.io/badge/license-MIT-d8453b" alt="MIT">
<a href="https://x.com/ludoonchart"><img src="https://img.shields.io/badge/follow-%40ludoonchart-000000?logo=x" alt="Follow on X"></a>
</p>

<h3 align="center">The strategy families behind the biggest quant funds, rebuilt from public research.<br>Formula, plain English, where it makes money, where it breaks, and a tested Python function for each.</h3>

---

## 🧠 What is this?

Most "trading strategy" repos give you code you can't trust or theory you can't run. This one gives you both, for 30 classic quant strategies:

- **The formula**, written out so you know exactly what is computed.
- **Plain English**: what the strategy is actually betting on, in two sentences.
- **Where it makes money** and **where it breaks**, because every edge has a failure mode.
- **An interview question** with a hidden answer, the kind asked at quant desks.
- **A Python function** that returns positions, plus a backtester with a one-bar lag and trading costs built in.
- **97 tests**, including a no-look-ahead test that changes every future price and checks that no past decision moves.

Only dependency: `numpy`.

<p align="center"><img src="assets/one-sheet.png" alt="All 30 strategies on one sheet" width="100%"></p>

## ⚡ Install

```bash
pip install git+https://github.com/4realinsane300/quant-strategies-playbook
```

or clone it and run the tests:

```bash
git clone https://github.com/4realinsane300/quant-strategies-playbook
cd quant-strategies-playbook
pip install -e ".[test]"
pytest -q
```

## 🚀 Quick start

```python
import qsp
from qsp import data

prices = data.trending()                           # synthetic market with real trends
pos = qsp.ma_crossover(prices, fast=20, slow=100)   # positions in [-1, 1]
bt = qsp.backtest(prices, pos, cost_bps=5)          # one-bar lag + 5 bps per trade

print(bt["sharpe"], bt["max_drawdown"], bt["turnover"])
```

Then see the lesson every quant learns the hard way:

```bash
python examples/quickstart.py
```

The same moving-average rule that wins on a trending market loses on a choppy one, and the Bollinger fade does the opposite. No strategy wins everywhere.

## 📚 The 30 strategies

### 1 · Trend following

_Buy what is going up, sell what is going down, and let winners run._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 01 | [Time-series momentum](docs/01-trend.md#01-time-series-momentum) | If an asset went up over the last year (skipping the last month), own it. | `qsp.ts_momentum` |
| 02 | [Moving-average crossover](docs/01-trend.md#02-moving-average-crossover) | When the fast average is above the slow average the trend is up, so be long. | `qsp.ma_crossover` |
| 03 | [Donchian breakout](docs/01-trend.md#03-donchian-breakout) | Buy when price makes a new 55-day high, get out when it makes a new 20-day low. | `qsp.donchian_breakout` |
| 04 | [MACD trend](docs/01-trend.md#04-macd-trend) | Measures whether the short-term trend is accelerating or slowing. | `qsp.macd_trend` |
| 05 | [Dual momentum](docs/01-trend.md#05-dual-momentum) | Pick the asset with the best 12-month return (relative momentum), but only buy it if that return is positive (absolute momentum). | `qsp.dual_momentum` |

### 2 · Mean reversion

_Fade moves that went too far, too fast, and wait for the snap back._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 06 | [Z-score reversion](docs/02-mean-reversion.md#06-z-score-reversion) | Measure how many standard deviations price is from its recent average. | `qsp.zscore_reversion` |
| 07 | [Bollinger band fade](docs/02-mean-reversion.md#07-bollinger-band-fade) | Buy when price closes below the lower band, sell when it closes above the upper band, take profit when it returns to the middle line. | `qsp.bollinger_fade` |
| 08 | [RSI reversion](docs/02-mean-reversion.md#08-rsi-reversion) | RSI compares average up moves to average down moves. | `qsp.rsi_reversion` |
| 09 | [Short-term reversal](docs/02-mean-reversion.md#09-short-term-reversal) | Across many stocks, buy last week's biggest losers and short last week's biggest winners, in equal dollar amounts. | `qsp.short_term_reversal` |
| 10 | [Ornstein-Uhlenbeck reversion](docs/02-mean-reversion.md#10-ornstein-uhlenbeck-reversion) | Fit a mean-reverting model to the recent log price, estimate how fast it pulls back (half-life), and only trade when the pull is fast enough to be worth waiting for. | `qsp.ou_reversion` |

### 3 · Statistical arbitrage

_Trade the gap between things that should move together._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 11 | [Pairs trading](docs/03-stat-arb.md#11-pairs-trading) | Find two assets that move together (two banks, two oil majors). | `qsp.pairs_trading` |
| 12 | [Kalman-filter pairs](docs/03-stat-arb.md#12-kalman-filter-pairs) | Same idea as pairs trading, but the hedge ratio is updated every bar by a Kalman filter instead of a fixed window, and the trade signal is the filter's own forecast error. | `qsp.kalman_pairs` |
| 13 | [ETF vs basket arbitrage](docs/03-stat-arb.md#13-etf-vs-basket-arbitrage) | An ETF should trade at the value of what it holds. | `qsp.basket_arb` |
| 14 | [PCA residual stat arb](docs/03-stat-arb.md#14-pca-residual-stat-arb) | Strip out the common moves of a whole universe (market, sectors) with principal components. | `qsp.pca_stat_arb` |
| 15 | [Lead-lag](docs/03-stat-arb.md#15-lead-lag) | When one market reliably moves first (futures before spot, large caps before small caps), use its move to position in the slower one. | `qsp.lead_lag` |

### 4 · Cross-sectional factors

_Rank many assets, buy the top, short the bottom, stay market neutral._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 16 | [Cross-sectional momentum](docs/04-cross-section.md#16-cross-sectional-momentum) | Rank all assets by their 12-month return (skipping the last month). | `qsp.xs_momentum` |
| 17 | [Low-volatility anomaly](docs/04-cross-section.md#17-low-volatility-anomaly) | Calm stocks have historically earned as much as or more than wild ones, with far less risk. | `qsp.low_volatility` |
| 18 | [Betting against beta](docs/04-cross-section.md#18-betting-against-beta) | Buy low-beta assets and lever them up, short high-beta assets and scale them down, so the whole book has zero market exposure and earns the beta mispricing. | `qsp.betting_against_beta` |
| 19 | [Factor long-short (value, quality...)](docs/04-cross-section.md#19-factor-long-short-value-quality) | A generic engine for any ranking you believe in: cheapness (value), profitability (quality), analyst revisions, sentiment. | `qsp.factor_long_short` |
| 20 | [Residual momentum](docs/04-cross-section.md#20-residual-momentum) | Momentum, but only the part a stock earned on its own after removing the market's influence. | `qsp.residual_momentum` |

### 5 · Risk premia & sizing

_Get paid for carrying risk others want to get rid of, in the right size._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 21 | [Volatility targeting](docs/05-risk-premia.md#21-volatility-targeting) | Size every position so the strategy runs at a constant risk level: smaller when the market is wild, bigger when it is calm. | `qsp.vol_targeting` |
| 22 | [Risk parity](docs/05-risk-premia.md#22-risk-parity) | Give each asset the same amount of risk, not the same amount of money. | `qsp.risk_parity` |
| 23 | [Carry](docs/05-risk-premia.md#23-carry) | Own what pays you to hold it (high interest rate currencies, futures in backwardation, positive funding) and short what costs you to hold. | `qsp.carry` |
| 24 | [Variance risk premium](docs/05-risk-premia.md#24-variance-risk-premium) | Options usually price in more movement than actually happens. | `qsp.variance_risk_premium` |
| 25 | [Term structure (contango / backwardation)](docs/05-risk-premia.md#25-term-structure-contango--backwardation) | When later futures are more expensive than near ones (contango), a long holder bleeds as contracts roll, so short the front. | `qsp.term_structure` |

### 6 · Regime, timing & glue

_Know when to switch, when to size up and how to combine signals._

| # | Strategy | In one line | Function |
|---:|---|---|---|
| 26 | [Efficiency-ratio regime switch](docs/06-regime.md#26-efficiency-ratio-regime-switch) | Measure how straight the recent path is. | `qsp.efficiency_regime` |
| 27 | [ATR volatility breakout](docs/06-regime.md#27-atr-volatility-breakout) | A move bigger than twice the normal daily range is unusual. | `qsp.atr_breakout` |
| 28 | [Turn-of-the-month effect](docs/06-regime.md#28-turn-of-the-month-effect) | Hold stocks only from the last trading day of each month to the third trading day of the next. | `qsp.turn_of_month` |
| 29 | [Fractional Kelly sizing](docs/06-regime.md#29-fractional-kelly-sizing) | Size a strategy by its own recent edge divided by its variance (the Kelly fraction), but only bet half of it, and never more than a cap. | `qsp.kelly_sizing` |
| 30 | [Ensemble vote](docs/06-regime.md#30-ensemble-vote) | Run several strategies and combine their positions. | `qsp.ensemble_vote` |

## 🧭 Your path

| You are | Start with | Then |
|---|---|---|
| **New to quant** | 01 Time-series momentum, 06 Z-score reversion | 26 Regime switch: see why both fail half the time |
| **Systematic trader** | 03 Donchian, 21 Volatility targeting | 29 Half Kelly, 30 Ensemble |
| **Crypto trader** | 02 MA crossover, 27 ATR breakout | 23 Carry (funding rates), 25 Term structure |
| **Stat arb curious** | 11 Pairs trading, 12 Kalman pairs | 14 PCA stat arb, 13 ETF arbitrage |
| **Equity / factor investor** | 16 Cross-sectional momentum, 17 Low vol | 18 Betting against beta, 20 Residual momentum |
| **Preparing for a quant interview** | Every <details> question in [docs](docs/) | 10 OU half-life, 29 Kelly, 30 Ensemble Sharpe |
| **Building an AI trading agent** | [`SKILL.md`](skills/quant-strategies-playbook/SKILL.md) | [`data/tutor_prompt.txt`](data/tutor_prompt.txt) |

## 🛡️ How every strategy is built

1. **Positions, not orders.** Each function returns target positions with the same shape as its prices. `+1` = fully long, `-1` = fully short, `NaN` during warm-up.
2. **One-bar lag.** A position decided at the close of bar `t` is held during bar `t+1`. The backtester applies the lag, so a strategy cannot trade on a price it has not seen.
3. **Costs are on.** `cost_bps` is charged on every unit of position change. Turn it up and watch which strategies survive.
4. **No look-ahead, tested.** [`tests/test_no_lookahead.py`](tests/test_no_lookahead.py) multiplies every price after bar 400 by 1.37 and checks that no position at or before bar 400 changes.
5. **Behaviour, tested.** [`tests/test_strategies.py`](tests/test_strategies.py) checks that each strategy earns on the market it is designed for and respects its limits (dollar neutral, gross exposure, bounded size).
6. **Docs that run.** [`tests/test_docs.py`](tests/test_docs.py) executes every code example in `docs/`.

## 🤖 Use it with any AI

- **Agents (Claude Code, Codex, Cursor, Grok Bot...)**: drop [`skills/quant-strategies-playbook/SKILL.md`](skills/quant-strategies-playbook/SKILL.md) into your agent's skills. It tells the agent to call the tested `qsp` functions instead of re-deriving the math, and to always backtest with costs.
- **Chat (ChatGPT, Claude, Gemini, Grok)**: paste [`data/tutor_prompt.txt`](data/tutor_prompt.txt). It turns the model into a tutor that picks 5 strategies for your level, runs them, and quizzes you.
- **Data**: all 30 strategies as [`data/strategies.json`](data/strategies.json) and [`data/strategies.csv`](data/strategies.csv) (formula, plain English, edge, failure mode, interview Q&A).

## 🧪 Sanity check on synthetic markets

<details>
<summary>Every strategy on the synthetic market it is designed for, 5 bps costs (click to open)</summary>

These markets are generated by [`qsp/data.py`](qsp/data.py) with an edge built in on purpose (a trend, a mean-reverting spread, a lagged follower). The numbers only show that each implementation does what it claims. **They say nothing about real-world profits**, where the same strategies earn far less, if anything, after costs. Regenerate with `python scripts/sanity.py`.

| # | Strategy | Synthetic market | Sharpe | Max drawdown |
|---:|---|---|---:|---:|
| 01 | Time-series momentum | trending | 2.23 | -29.3% |
| 02 | MA crossover | trending | 3.33 | -20.6% |
| 03 | Donchian breakout | trending | 4.04 | -14.3% |
| 04 | MACD trend | trending | 0.51 | -29.7% |
| 05 | Dual momentum | 5-asset momentum panel | 5.67 | -22.0% |
| 06 | Z-score reversion | mean-reverting | 1.82 | -6.8% |
| 07 | Bollinger fade | mean-reverting | 2.41 | -5.0% |
| 08 | RSI reversion | mean-reverting | 1.08 | -1.2% |
| 09 | Short-term reversal | 20-asset reversal panel | 12.76 | -2.3% |
| 10 | OU reversion | mean-reverting | 2.97 | -5.3% |
| 11 | Pairs trading | cointegrated pair | 0.51 | -3.1% |
| 12 | Kalman pairs | cointegrated pair | 1.03 | -2.1% |
| 13 | ETF vs basket arb | ETF with mispricing | 1.12 | -0.8% |
| 14 | PCA stat arb | 20-asset reversal panel | 1.20 | -5.9% |
| 15 | Lead-lag | lagged follower | 12.97 | -2.1% |
| 16 | Cross-sectional momentum | 20-asset momentum panel | 10.28 | -8.7% |
| 17 | Low volatility | 20-asset panel | 0.26 | -11.0% |
| 18 | Betting against beta | 20-asset panel | 0.45 | -10.8% |
| 20 | Residual momentum | 20-asset momentum panel | 11.54 | -5.4% |
| 21 | Volatility targeting | random walk, 35% vol | 0.69 | -16.3% |
| 22 | Risk parity | 20-asset panel | 0.70 | -26.2% |
| 26 | Efficiency-ratio regime | trending | 2.51 | -21.4% |
| 27 | ATR breakout | trending | 3.97 | -16.0% |
| 29 | Half-Kelly on MA crossover | trending | 3.34 | -37.7% |
| 30 | Ensemble of 3 trend rules | trending | 2.95 | -17.5% |

</details>

## 🗂️ Repo layout

```
qsp/                 the package: core.py (indicators, backtest, metrics), data.py, one module per family
docs/                one page per family: formula, plain English, edge, failure mode, code, interview Q&A
tests/               97 tests: core, no look-ahead, behaviour, docs examples
data/                strategies.json, strategies.csv, tutor_prompt.txt
skills/              SKILL.md for coding agents
examples/            quickstart.py
scripts/             catalog.py (single source of truth), build_docs.py, sanity.py
```

## ⭐ Support

If this saved you a week of reading papers, star the repo and follow [@ludoonchart](https://x.com/ludoonchart) on X for the next drop.

## ⚖️ License & disclaimer

MIT. Educational and research material only, **not financial advice**. Backtests are not promises: every strategy here has lost money for long stretches in real markets. Paper trade first, test on data you did not tune on, and never risk money you cannot afford to lose. Not affiliated with any fund or firm mentioned.

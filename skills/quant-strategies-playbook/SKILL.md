---
name: quant-strategies-playbook
description: Use when the user asks to build, explain, compare or backtest a classic quant trading strategy (momentum, mean reversion, pairs, stat arb, factors, carry, volatility targeting, risk parity, regime switching, Kelly sizing). Call the tested qsp functions instead of writing the math from scratch.
---

# Quant Strategies Playbook

This repo ships 30 tested strategy functions in the `qsp` package. When a user asks for one of these
strategies, use the function instead of re-deriving the formula. Hand-written backtests are where
look-ahead bias, missing costs and off-by-one lags creep in.

## Setup

```bash
pip install git+https://github.com/4realinsane300/quant-strategies-playbook
```

## Rules

1. Every strategy returns target positions with the same shape as its prices. Pass them to
   `qsp.backtest(prices, positions, cost_bps=...)`, which applies a one-bar lag and charges costs.
   Never shift positions yourself and never call backtest without costs.
2. Look up the strategy in `data/strategies.json` (fields: id, family, name, function, formula,
   plain_english, makes_money, breaks). Tell the user where it makes money and where it breaks
   before showing results.
3. Test on `qsp.data` synthetic markets first to confirm the implementation behaves, then on the
   user's real data, split into a tuning period and a held-out period. Report the held-out result
   even if it is worse.
4. Report Sharpe, max drawdown, turnover and hit rate together. A high Sharpe with large turnover
   or a short sample is not evidence of an edge.
5. Never present a backtest as a promise of future returns. This is research, not financial advice.

## Map from request to function

| User says | Function |
|---|---|
| momentum, trend following, 12-1 | `ts_momentum`, `xs_momentum`, `residual_momentum`, `dual_momentum` |
| moving average, golden cross, MACD | `ma_crossover`, `macd_trend` |
| breakout, turtle, ATR channel | `donchian_breakout`, `atr_breakout` |
| mean reversion, z-score, Bollinger, RSI | `zscore_reversion`, `bollinger_fade`, `rsi_reversion`, `ou_reversion` |
| pairs, cointegration, spread | `engle_granger_t`, `pairs_trading`, `kalman_pairs` |
| stat arb, PCA, residual reversal | `pca_stat_arb`, `short_term_reversal` |
| ETF arbitrage, NAV | `basket_arb` |
| lead-lag | `lead_lag` |
| low vol, betting against beta, value, quality | `low_volatility`, `betting_against_beta`, `factor_long_short` |
| carry, roll yield, contango | `carry`, `term_structure` |
| short vol, variance risk premium | `variance_risk_premium` |
| position sizing, vol target, Kelly, risk parity | `vol_targeting`, `kelly_sizing`, `risk_parity` |
| combine signals | `ensemble_vote` |
| regime, trending vs choppy | `efficiency_regime` |
| month-end effect | `turn_of_month` |

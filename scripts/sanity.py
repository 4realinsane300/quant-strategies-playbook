"""Run every strategy on the synthetic market it is designed for and print a markdown table.

These are teaching markets with a built-in edge, so the numbers only show that each
implementation does what it claims. They say nothing about real-world profits.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import qsp
from qsp import data

COST = 5
rows = []


def add(n, name, p, pos, market):
    bt = qsp.backtest(p, pos, cost_bps=COST)
    rows.append((n, name, market, bt["sharpe"], bt["max_drawdown"]))


t, m = data.trending(), data.mean_reverting()
o, h, l, c = data.ohlc(t)
y, x = data.cointegrated_pair(); YX = np.column_stack([y, x])
Pm, mk, _ = data.panel(momentum=1.0)
Pr, _, _ = data.panel(reversal=0.3, seed=7)
P0, mk0, _ = data.panel()
add(1, "Time-series momentum", t, qsp.ts_momentum(t, 120, 5), "trending")
add(2, "MA crossover", t, qsp.ma_crossover(t, 20, 100), "trending")
add(3, "Donchian breakout", t, qsp.donchian_breakout(t), "trending")
add(4, "MACD trend", t, qsp.macd_trend(t), "trending")
P5, _, _ = data.panel(1500, 5, momentum=1.0)
add(5, "Dual momentum", P5, qsp.dual_momentum(P5, 120), "5-asset momentum panel")
add(6, "Z-score reversion", m, qsp.zscore_reversion(m), "mean-reverting")
add(7, "Bollinger fade", m, qsp.bollinger_fade(m), "mean-reverting")
add(8, "RSI reversion", m, qsp.rsi_reversion(m), "mean-reverting")
add(9, "Short-term reversal", Pr, qsp.short_term_reversal(Pr, 1), "20-asset reversal panel")
add(10, "OU reversion", m, qsp.ou_reversion(m), "mean-reverting")
add(11, "Pairs trading", YX, qsp.pairs_trading(y, x), "cointegrated pair")
add(12, "Kalman pairs", YX, qsp.kalman_pairs(y, x), "cointegrated pair")
rng = np.random.default_rng(9); comps, _, _ = data.panel(1500, 5, seed=9); w = np.full(5, .2); gap = np.zeros(1500)
for i in range(1, 1500): gap[i] = .9 * gap[i - 1] + .003 * rng.standard_normal()
etf = comps @ w * np.exp(gap)
add(13, "ETF vs basket arb", np.column_stack([etf, comps]), qsp.basket_arb(etf, comps, w), "ETF with mispricing")
add(14, "PCA stat arb", Pr, qsp.pca_stat_arb(Pr, 60), "20-asset reversal panel")
lr = .01 * rng.standard_normal(1500); fr = np.r_[0, .6 * lr[:-1]] + .004 * rng.standard_normal(1500)
lead, foll = 100 * np.exp(np.cumsum(lr)), 100 * np.exp(np.cumsum(fr))
add(15, "Lead-lag", foll, qsp.lead_lag(lead, foll), "lagged follower")
add(16, "Cross-sectional momentum", Pm, qsp.xs_momentum(Pm, 120, 5), "20-asset momentum panel")
add(17, "Low volatility", P0, qsp.low_volatility(P0), "20-asset panel")
add(18, "Betting against beta", P0, qsp.betting_against_beta(P0, mk0, 120), "20-asset panel")
add(20, "Residual momentum", Pm, qsp.residual_momentum(Pm, mk, 120, 5), "20-asset momentum panel")
g = data.gbm(1500, sigma=.35, seed=3)
add(21, "Volatility targeting", g, qsp.vol_targeting(np.ones_like(g), g), "random walk, 35% vol")
add(22, "Risk parity", P0, qsp.risk_parity(P0), "20-asset panel")
add(26, "Efficiency-ratio regime", t, qsp.efficiency_regime(t), "trending")
add(27, "ATR breakout", c, qsp.atr_breakout(h, l, c), "trending")
add(29, "Half-Kelly on MA crossover", t, qsp.kelly_sizing(qsp.ma_crossover(t, 20, 100), t, 252), "trending")
add(30, "Ensemble of 3 trend rules", t, qsp.ensemble_vote(qsp.ts_momentum(t, 120, 5), qsp.ma_crossover(t, 20, 100), qsp.macd_trend(t)), "trending")
print("| # | Strategy | Synthetic market | Sharpe | Max drawdown |\n|---:|---|---|---:|---:|")
for n, name, mkt, s, dd in rows:
    print(f"| {n:02d} | {name} | {mkt} | {s:.2f} | {dd*100:.1f}% |")

"""Behaviour tests: each strategy earns on the market it is designed for, after costs,
and its positions respect the limits the docs promise."""
import numpy as np
import pytest

import qsp
from qsp import data

COST = 2  # bps per unit of turnover


def sr(prices, pos, cost=COST):
    return qsp.backtest(prices, pos, cost_bps=cost)["sharpe"]


# ---------------------------------------------------------------- 1. trend
@pytest.mark.parametrize("fn", [
    lambda p: qsp.ts_momentum(p, 120, 5),
    lambda p: qsp.ma_crossover(p, 20, 100),
    qsp.donchian_breakout,
    qsp.macd_trend,
])
def test_trend_wins_in_trending_market(fn):
    p = data.trending()
    assert sr(p, fn(p)) > 0.3


def test_trend_positions_are_bounded():
    p = data.trending()
    for pos in (qsp.ts_momentum(p), qsp.ma_crossover(p), qsp.donchian_breakout(p), qsp.macd_trend(p)):
        assert np.nanmax(np.abs(pos)) <= 1


def test_ma_crossover_rejects_bad_windows():
    with pytest.raises(ValueError):
        qsp.ma_crossover(data.gbm(), 200, 50)


def test_dual_momentum_holds_one_asset_or_cash():
    P, _, _ = data.panel(600, 5, momentum=1.0)
    pos = qsp.dual_momentum(P, 120)
    rows = pos[~np.isnan(pos).any(axis=1)]
    assert np.all(rows.sum(axis=1) <= 1 + 1e-12) and np.all((rows == 0) | (rows == 1))


# ---------------------------------------------------------------- 2. mean reversion
@pytest.mark.parametrize("fn", [qsp.zscore_reversion, qsp.bollinger_fade, qsp.rsi_reversion, qsp.ou_reversion])
def test_reversion_wins_in_mean_reverting_market(fn):
    m = data.mean_reverting()
    assert sr(m, fn(m)) > 0.3


def test_reversion_loses_its_edge_in_trends():
    p = data.trending()
    m = data.mean_reverting()
    assert sr(p, qsp.zscore_reversion(p)) < sr(m, qsp.zscore_reversion(m))


def test_ou_fit_recovers_half_life():
    m = data.mean_reverting(5000, theta=0.08)
    theta, mean, hl = qsp.ou_fit(np.log(m))
    assert abs(theta - 0.08) < 0.02 and abs(hl - np.log(2) / 0.08) < 3


def test_short_term_reversal_is_dollar_neutral_and_wins():
    P, _, _ = data.panel(1200, 20, reversal=0.3, seed=7)
    pos = qsp.short_term_reversal(P, 1)
    rows = pos[~np.isnan(pos).any(axis=1)]
    assert np.allclose(rows.sum(axis=1), 0) and np.allclose(np.abs(rows).sum(axis=1), 1)
    assert sr(P, pos, 1) > 1


# ---------------------------------------------------------------- 3. stat arb
def test_engle_granger_separates_cointegrated_from_random():
    y, x = data.cointegrated_pair()
    a, b = data.gbm(1500, seed=11), data.gbm(1500, seed=12)
    assert qsp.engle_granger_t(y, x) < -3.4 < qsp.engle_granger_t(a, b)


def test_hedge_ratio_close_to_truth():
    y, x = data.cointegrated_pair(beta=1.5)
    assert abs(qsp.hedge_ratio(y, x) - 1.5) < 0.15


@pytest.mark.parametrize("fn", [qsp.pairs_trading, qsp.kalman_pairs])
def test_pairs_win_on_cointegrated_pair(fn):
    y, x = data.cointegrated_pair()
    P = np.column_stack([y, x])
    pos = fn(y, x)
    assert pos.shape == P.shape
    assert np.nanmax(np.abs(pos).sum(axis=1)) <= 1 + 1e-9
    assert sr(P, pos) > 0.3


def test_basket_arb_captures_etf_mispricing():
    rng = np.random.default_rng(9)
    comps, _, _ = data.panel(1200, 5, seed=9)
    w = np.full(5, 0.2)
    nav = comps @ w
    gap = np.zeros(1200)
    for t in range(1, 1200):
        gap[t] = 0.9 * gap[t - 1] + 0.003 * rng.standard_normal()
    etf = nav * np.exp(gap)
    P = np.column_stack([etf, comps])
    pos = qsp.basket_arb(etf, comps, w)
    assert pos.shape == P.shape and sr(P, pos, 1) > 0.5


def test_pca_stat_arb_is_dollar_neutral():
    P, _, _ = data.panel(500, 10, reversal=0.3, seed=7)
    pos = qsp.pca_stat_arb(P, 60)
    rows = pos[~np.isnan(pos).any(axis=1)]
    assert np.allclose(rows.sum(axis=1), 0, atol=1e-9)


def test_pca_stat_arb_wins_with_reversal():
    P, _, _ = data.panel(1200, 20, reversal=0.3, seed=7)
    assert sr(P, qsp.pca_stat_arb(P, 60), 1) > 0.5


def test_lead_lag_wins_when_follower_is_late():
    rng = np.random.default_rng(10)
    lr = 0.01 * rng.standard_normal(1500)
    follower_r = np.r_[0, 0.6 * lr[:-1]] + 0.004 * rng.standard_normal(1500)
    leader, follower = 100 * np.exp(np.cumsum(lr)), 100 * np.exp(np.cumsum(follower_r))
    assert sr(follower, qsp.lead_lag(leader, follower)) > 1


# ---------------------------------------------------------------- 4. cross-section
def test_rank_long_short_is_dollar_neutral():
    w = qsp.rank_long_short(np.arange(10.0), 0.2)
    assert np.isclose(w.sum(), 0) and np.isclose(np.abs(w).sum(), 1)
    assert w[-1] > 0 and w[0] < 0


def test_xs_and_residual_momentum_win_with_momentum():
    P, m, _ = data.panel(1500, 20, momentum=1.0)
    assert sr(P, qsp.xs_momentum(P, 120, 5)) > 0.5
    assert sr(P, qsp.residual_momentum(P, m, 120, 5)) > 0.5


def test_low_vol_and_bab_tilt_correctly():
    P, m, betas = data.panel(800, 10)
    lv = qsp.low_volatility(P, 60)[-1]
    assert lv[np.argmin(np.arange(10))] > 0 and lv[-1] < 0  # asset 0 = lowest vol by construction
    bab = qsp.betting_against_beta(P, m, 200)[-1]
    assert bab[np.argmin(betas)] > 0 and bab[np.argmax(betas)] < 0


def test_factor_long_short_rebalances_on_schedule():
    S = np.tile(np.arange(10.0), (100, 1))
    S[50:] = S[50:, ::-1]
    pos = qsp.factor_long_short(S, 0.2, rebalance=21)
    assert np.allclose(pos[50], pos[0]) and not np.allclose(pos[63], pos[0])


# ---------------------------------------------------------------- 5. risk premia & sizing
def test_vol_targeting_hits_target():
    p = data.gbm(3000, sigma=0.35, seed=3)
    pos = qsp.vol_targeting(np.ones_like(p), p, target_vol=0.10)
    bt = qsp.backtest(p, pos)
    assert 0.07 < bt["vol"] < 0.13


def test_risk_parity_weights():
    P, _, _ = data.panel(500, 6, beta_spread=0.0)
    w = qsp.risk_parity(P, 60)[-1]
    assert np.isclose(w.sum(), 1) and w[0] > w[-1]


def test_carry_longs_high_carry():
    C = np.tile(np.array([0.01, 0.05, -0.02, 0.03, 0.0]), (10, 1))
    w = qsp.carry(C, 0.2)[-1]
    assert w[1] > 0 and w[2] < 0 and np.isclose(w.sum(), 0)


def test_variance_risk_premium_signal():
    p = data.gbm(300, sigma=0.15, seed=4)
    assert np.nanmin(qsp.variance_risk_premium(np.full(300, 0.40), p)) == -1
    assert np.nanmax(np.abs(qsp.variance_risk_premium(np.full(300, 0.05), p))) == 0


def test_term_structure_signs():
    s = qsp.term_structure(np.array([20.0, 20.0, 20.0]), np.array([22.0, 20.0, 18.0]))
    assert list(s) == [-1.0, 0.0, 1.0]


# ---------------------------------------------------------------- 6. regime & glue
def test_efficiency_regime_adapts():
    t, m = data.trending(), data.mean_reverting()
    assert sr(t, qsp.efficiency_regime(t)) > 0 and sr(m, qsp.efficiency_regime(m)) > 0


def test_atr_breakout_in_trend():
    o, h, l, c = data.ohlc(data.trending())
    assert sr(c, qsp.atr_breakout(h, l, c)) > 0.3


def test_turn_of_month_window():
    pos = qsp.turn_of_month(data.month_ids(63, 21), last_days=1, first_days=3)
    # decide at t, hold t+1: hold bars 0-2 and 20 of each month
    held = np.r_[0, pos[:-1]]
    assert list(np.flatnonzero(held[:42])) == [1, 2, 20, 21, 22, 23, 41]


def test_kelly_sizing_is_bounded_and_scales_good_signals_up():
    p = data.trending()
    sig = qsp.ma_crossover(p, 20, 100)
    k = qsp.kelly_sizing(sig, p, 252, 0.5, 2.0)
    assert np.nanmax(np.abs(k)) <= 2 + 1e-12 and np.nanmax(np.abs(k)) > 0


def test_ensemble_vote():
    a, b, c = np.ones(5), np.ones(5), -np.ones(5)
    assert np.allclose(qsp.ensemble_vote(a, b, c), 1 / 3)
    assert np.allclose(qsp.ensemble_vote(a, b, c, threshold=0.5), 0)


def test_every_strategy_is_exported():
    assert len(qsp.STRATEGIES) == 30 and len(set(qsp.STRATEGIES)) == 30

import numpy as np
import pytest

from qsp import core


def test_returns_and_log_returns():
    p = np.array([100.0, 110.0, 99.0])
    assert np.allclose(core.returns(p), [0, 0.1, -0.1])
    assert np.allclose(core.log_returns(p)[1], np.log(1.1))


def test_sma_and_ema():
    x = np.arange(1, 11, dtype=float)
    s = core.sma(x, 3)
    assert np.isnan(s[1]) and s[2] == 2 and s[-1] == 9
    e = core.ema(np.ones(20), 5)
    assert np.allclose(e, 1)


def test_rsi_bounds_and_extremes():
    up = np.linspace(100, 200, 60)
    assert core.rsi(up, 14)[-1] == 100
    noise = 100 + np.cumsum(np.random.default_rng(0).standard_normal(300))
    r = core.rsi(noise, 14)
    assert np.nanmin(r) >= 0 and np.nanmax(r) <= 100


def test_efficiency_ratio_line_vs_noise():
    line = np.linspace(100, 120, 50)
    assert np.isclose(core.efficiency_ratio(line, 10)[-1], 1.0)
    zigzag = np.tile([100.0, 101.0], 25)
    assert core.efficiency_ratio(zigzag, 10)[-1] < 0.15


def test_backtest_applies_one_bar_lag():
    p = np.array([100.0, 110.0, 121.0, 108.9])
    pos = np.array([1.0, 1.0, 0.0, 0.0])
    bt = core.backtest(p, pos)
    # held during bar 1 and bar 2 (decided at 0 and 1), flat during bar 3
    assert np.allclose(bt["returns"], [0, 0.1, 0.1, 0])


def test_backtest_charges_costs_on_changes():
    p = np.full(5, 100.0)
    pos = np.array([1.0, -1.0, 1.0, -1.0, 0.0])
    bt = core.backtest(p, pos, cost_bps=10)
    assert np.isclose(bt["costs"].sum(), (1 + 2 + 2 + 2 + 1) * 10 / 1e4)
    assert bt["total_return"] < 0


def test_backtest_shape_check():
    with pytest.raises(ValueError):
        core.backtest(np.ones(10), np.ones(9))


def test_metrics():
    eq = np.array([1.0, 1.2, 0.9, 1.0, 1.5])
    assert np.isclose(core.max_drawdown(eq), 0.9 / 1.2 - 1)
    r = np.array([0.01, -0.01] * 50)
    assert abs(core.sharpe(r)) < 1e-9
    assert core.hit_rate(np.array([0.1, -0.1, 0, 0.2])) == 2 / 3


def test_rolling_beta_recovers_slope():
    rng = np.random.default_rng(1)
    m = rng.standard_normal(500) * 0.01
    a = 1.7 * m + rng.standard_normal(500) * 0.001
    assert abs(core.rolling_beta(a, m, 250)[-1] - 1.7) < 0.05

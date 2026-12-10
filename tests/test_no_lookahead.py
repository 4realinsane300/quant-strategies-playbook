"""Every strategy must decide position t using only data up to t.

We change every price after bar t0 and check that no position at or before t0 moves.
"""
import numpy as np
import pytest

import qsp
from qsp import data

T0 = 400


def _bump(a, t0=T0):
    b = np.array(a, dtype=float, copy=True)
    b[t0 + 1 :] *= 1.37
    return b


SINGLE = [
    ("ts_momentum", lambda p: qsp.ts_momentum(p, 120, 5)),
    ("ma_crossover", lambda p: qsp.ma_crossover(p, 20, 100)),
    ("donchian_breakout", qsp.donchian_breakout),
    ("macd_trend", qsp.macd_trend),
    ("zscore_reversion", qsp.zscore_reversion),
    ("bollinger_fade", qsp.bollinger_fade),
    ("rsi_reversion", qsp.rsi_reversion),
    ("ou_reversion", qsp.ou_reversion),
    ("efficiency_regime", qsp.efficiency_regime),
    ("vol_targeting", lambda p: qsp.vol_targeting(np.ones_like(p), p)),
    ("kelly_sizing", lambda p: qsp.kelly_sizing(qsp.ma_crossover(p, 20, 100), p, 120)),
]


@pytest.mark.parametrize("name,fn", SINGLE, ids=[s[0] for s in SINGLE])
def test_single_asset_no_lookahead(name, fn):
    p = data.trending(900)
    a, b = fn(p), fn(_bump(p))
    assert np.allclose(np.nan_to_num(a[: T0 + 1]), np.nan_to_num(b[: T0 + 1])), name


PANEL = [
    ("dual_momentum", lambda P, m: qsp.dual_momentum(P, 120)),
    ("short_term_reversal", lambda P, m: qsp.short_term_reversal(P, 5)),
    ("xs_momentum", lambda P, m: qsp.xs_momentum(P, 120, 5)),
    ("low_volatility", lambda P, m: qsp.low_volatility(P, 60)),
    ("betting_against_beta", lambda P, m: qsp.betting_against_beta(P, m, 120)),
    ("residual_momentum", lambda P, m: qsp.residual_momentum(P, m, 120, 5)),
    ("risk_parity", lambda P, m: qsp.risk_parity(P, 60)),
    ("pca_stat_arb", lambda P, m: qsp.pca_stat_arb(P, 60)),
]


@pytest.mark.parametrize("name,fn", PANEL, ids=[s[0] for s in PANEL])
def test_panel_no_lookahead(name, fn):
    P, m, _ = data.panel(700, 10)
    a = fn(P, m)
    b = fn(_bump(P), _bump(m))
    assert np.allclose(np.nan_to_num(a[: T0 + 1]), np.nan_to_num(b[: T0 + 1])), name


def test_pairs_no_lookahead():
    y, x = data.cointegrated_pair(800)
    for fn in (qsp.pairs_trading, qsp.kalman_pairs):
        a, b = fn(y, x), fn(_bump(y), _bump(x))
        assert np.allclose(np.nan_to_num(a[: T0 + 1]), np.nan_to_num(b[: T0 + 1]))


def test_atr_breakout_no_lookahead():
    o, h, l, c = data.ohlc(data.trending(800))
    a = qsp.atr_breakout(h, l, c)
    b = qsp.atr_breakout(_bump(h), _bump(l), _bump(c))
    assert np.allclose(np.nan_to_num(a[: T0 + 1]), np.nan_to_num(b[: T0 + 1]))

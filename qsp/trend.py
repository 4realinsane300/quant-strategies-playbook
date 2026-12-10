"""Family 1 - Trend following: buy what is going up, sell what is going down."""
from __future__ import annotations

import numpy as np

from .core import _as_float, ema, rolling_max, rolling_min, sma

__all__ = ["ts_momentum", "ma_crossover", "donchian_breakout", "macd_trend", "dual_momentum"]


def ts_momentum(prices, lookback: int = 252, skip: int = 21) -> np.ndarray:
    """01 Time-series momentum.

    signal_t = sign(P_{t-skip} / P_{t-lookback} - 1)

    Long if the asset rose over the lookback window (ignoring the most recent
    `skip` bars, which tend to reverse), short if it fell.
    """
    p = _as_float(prices)
    pos = np.full(p.shape, np.nan)
    for t in range(lookback, len(p)):
        pos[t] = np.sign(p[t - skip] / p[t - lookback] - 1.0)
    return pos


def ma_crossover(prices, fast: int = 50, slow: int = 200) -> np.ndarray:
    """02 Moving-average crossover.

    signal_t = +1 if SMA_fast > SMA_slow else -1
    """
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    p = _as_float(prices)
    f, s = sma(p, fast), sma(p, slow)
    pos = np.where(f > s, 1.0, -1.0)
    pos[np.isnan(s)] = np.nan
    return pos


def donchian_breakout(prices, entry: int = 55, exit: int = 20) -> np.ndarray:
    """03 Donchian channel breakout (the classic "turtle" rule).

    Go long when the close breaks above the highest close of the previous
    `entry` bars, short when it breaks below the lowest. Exit a long when the
    close falls below the lowest close of the previous `exit` bars (and vice versa).
    """
    p = _as_float(prices)
    hi_e, lo_e = rolling_max(p, entry), rolling_min(p, entry)
    hi_x, lo_x = rolling_max(p, exit), rolling_min(p, exit)
    pos = np.full(p.shape, np.nan)
    cur = 0.0
    for t in range(entry, len(p)):
        if cur <= 0 and p[t] > hi_e[t - 1]:
            cur = 1.0
        elif cur >= 0 and p[t] < lo_e[t - 1]:
            cur = -1.0
        elif cur > 0 and p[t] < lo_x[t - 1]:
            cur = 0.0
        elif cur < 0 and p[t] > hi_x[t - 1]:
            cur = 0.0
        pos[t] = cur
    return pos


def macd_trend(prices, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    """04 MACD trend.

    MACD_t = EMA_fast - EMA_slow ;  signal line = EMA_signal(MACD)
    position = sign(MACD - signal line)
    """
    p = _as_float(prices)
    m = ema(p, fast) - ema(p, slow)
    pos = np.sign(m - ema(m, signal))
    pos[:slow] = np.nan
    return pos


def dual_momentum(prices, lookback: int = 252, cash_col: int | None = None) -> np.ndarray:
    """05 Dual momentum (relative + absolute).

    Each bar, rank assets by their lookback return and hold only the best one,
    but only if its own return is positive. Otherwise hold cash (or `cash_col`).
    """
    p = _as_float(prices)
    if p.ndim != 2:
        raise ValueError("dual_momentum needs a (T, N) price matrix")
    T, N = p.shape
    pos = np.full(p.shape, np.nan)
    for t in range(lookback, T):
        mom = p[t] / p[t - lookback] - 1.0
        w = np.zeros(N)
        cand = [i for i in range(N) if i != cash_col]
        best = max(cand, key=lambda i: mom[i])
        if mom[best] > 0:
            w[best] = 1.0
        elif cash_col is not None:
            w[cash_col] = 1.0
        pos[t] = w
    return pos

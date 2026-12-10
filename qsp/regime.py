"""Family 6 - Regime, timing and portfolio glue: when to switch, when to size up, how to combine."""
from __future__ import annotations

import numpy as np

from .core import _as_float, atr, efficiency_ratio, log_returns, sma, zscore

__all__ = ["efficiency_regime", "atr_breakout", "turn_of_month", "kelly_sizing", "ensemble_vote"]


def efficiency_regime(prices, n: int = 15, threshold: float = 0.3, z_window: int = 20) -> np.ndarray:
    """26 Efficiency-ratio regime switch.

    ER = |P_t - P_{t-n}| / sum|dP| over n bars. When ER > threshold the market is
    trending: follow the n-bar direction. Otherwise it is chopping: fade the z-score.
    """
    p = _as_float(prices)
    er = efficiency_ratio(p, n)
    z = zscore(p, z_window)
    pos = np.full(p.shape, np.nan)
    for t in range(max(n, z_window), len(p)):
        if er[t] > threshold:
            pos[t] = np.sign(p[t] - p[t - n])
        else:
            pos[t] = -np.clip(z[t] / 2.0, -1, 1)
    return pos


def atr_breakout(high, low, close, n: int = 20, k: float = 2.0) -> np.ndarray:
    """27 ATR volatility breakout.

    Go long when the close moves more than k * ATR above the n-bar average, short when
    it moves k * ATR below. Exit when it comes back to the average.
    """
    c = _as_float(close)
    a = atr(high, low, close, n)
    m = sma(c, n)
    pos = np.full(c.shape, np.nan)
    cur = 0.0
    for t in range(n, len(c)):
        if not np.isfinite(a[t - 1]):
            continue
        up, dn = m[t - 1] + k * a[t - 1], m[t - 1] - k * a[t - 1]
        if c[t] > up:
            cur = 1.0
        elif c[t] < dn:
            cur = -1.0
        elif (cur > 0 and c[t] < m[t]) or (cur < 0 and c[t] > m[t]):
            cur = 0.0
        pos[t] = cur
    return pos


def turn_of_month(month_ids, last_days: int = 1, first_days: int = 3) -> np.ndarray:
    """28 Turn-of-the-month effect.

    Hold the asset from the last `last_days` trading days of each month through the first
    `first_days` of the next (when pension flows and salary investing tend to arrive).
    `month_ids` is an integer label per bar; the position decided at bar t is held at t+1.
    """
    m = np.asarray(month_ids)
    T = len(m)
    start = np.r_[0, np.flatnonzero(np.diff(m)) + 1]
    ends = np.r_[start[1:], T]
    hold = np.zeros(T, dtype=bool)          # bars that sit inside the turn-of-month window
    for s, e in zip(start, ends):
        hold[s : min(e, s + first_days)] = True
        hold[max(s, e - last_days) : e] = True
    pos = np.zeros(T)
    pos[:-1] = hold[1:].astype(float)        # decide at t, hold during t+1
    return pos


def kelly_sizing(signal, prices, window: int = 252, fraction: float = 0.5, cap: float = 2.0) -> np.ndarray:
    """29 Fractional Kelly sizing.

    f* = mu / sigma^2 of the strategy's own past returns (rolling). Scale the signal by
    fraction * f*, clipped to [0, cap]. Half Kelly keeps most of the growth with far
    smaller drawdowns than full Kelly.
    """
    s = np.nan_to_num(_as_float(signal))
    r = log_returns(_as_float(prices))
    strat = np.zeros_like(r)
    strat[1:] = s[:-1] * r[1:]
    out = np.full(s.shape, np.nan)
    for t in range(window, len(r)):
        w = strat[t - window + 1 : t + 1]
        var = w.var(ddof=1)
        f = w.mean() / var if var > 0 else 0.0
        out[t] = s[t] * float(np.clip(fraction * f, 0.0, cap))
    return out


def ensemble_vote(*position_series, weights=None, threshold: float = 0.0) -> np.ndarray:
    """30 Ensemble vote.

    Combine several strategies' positions into one: weighted average, then keep the
    sign only when agreement is stronger than `threshold`. Diversifying across
    signals is the closest thing to a free lunch in quant.
    """
    P = np.array([np.nan_to_num(_as_float(p)) for p in position_series])
    w = np.ones(len(P)) if weights is None else _as_float(weights)
    avg = np.tensordot(w / w.sum(), P, axes=1)
    return np.where(np.abs(avg) > threshold, avg, 0.0)

"""Family 2 - Mean reversion: fade moves that went too far, too fast."""
from __future__ import annotations

import numpy as np

from .core import _as_float, rsi, sma, zscore

__all__ = ["zscore_reversion", "bollinger_fade", "rsi_reversion", "short_term_reversal", "ou_reversion", "ou_fit"]


def zscore_reversion(prices, window: int = 20, entry: float = 2.0, exit: float = 0.5) -> np.ndarray:
    """06 Z-score reversion with hysteresis.

    z_t = (P_t - mean_n) / std_n
    enter short when z > entry, long when z < -entry; close when |z| < exit.
    """
    z = zscore(_as_float(prices), window)
    pos = np.full(z.shape, np.nan)
    cur = 0.0
    for t in range(len(z)):
        if np.isnan(z[t]):
            continue
        if cur == 0 and z[t] > entry:
            cur = -1.0
        elif cur == 0 and z[t] < -entry:
            cur = 1.0
        elif cur != 0 and abs(z[t]) < exit:
            cur = 0.0
        pos[t] = cur
    return pos


def bollinger_fade(prices, window: int = 20, k: float = 2.0) -> np.ndarray:
    """07 Bollinger band fade.

    bands = SMA_n +/- k * std_n. Buy a close below the lower band, sell a close
    above the upper band, and exit when price crosses back over the middle line.
    """
    p = _as_float(prices)
    m = sma(p, window)
    z = zscore(p, window)
    pos = np.full(p.shape, np.nan)
    cur = 0.0
    for t in range(len(p)):
        if np.isnan(z[t]):
            continue
        if z[t] < -k:
            cur = 1.0
        elif z[t] > k:
            cur = -1.0
        elif (cur > 0 and p[t] >= m[t]) or (cur < 0 and p[t] <= m[t]):
            cur = 0.0
        pos[t] = cur
    return pos


def rsi_reversion(prices, n: int = 14, low: float = 30.0, high: float = 70.0, exit: float = 50.0) -> np.ndarray:
    """08 RSI reversion.

    Long when RSI < low, short when RSI > high, flat once RSI crosses back through `exit`.
    """
    r = rsi(_as_float(prices), n)
    pos = np.full(r.shape, np.nan)
    cur = 0.0
    for t in range(len(r)):
        if np.isnan(r[t]):
            continue
        if r[t] < low:
            cur = 1.0
        elif r[t] > high:
            cur = -1.0
        elif (cur > 0 and r[t] >= exit) or (cur < 0 and r[t] <= exit):
            cur = 0.0
        pos[t] = cur
    return pos


def short_term_reversal(prices, lookback: int = 5, quantile: float = 0.2) -> np.ndarray:
    """09 Cross-sectional short-term reversal.

    Rank assets by their last `lookback`-bar return. Buy the worst `quantile`,
    short the best `quantile`, equal weight, dollar neutral (weights sum to 0,
    gross exposure 1).
    """
    p = _as_float(prices)
    if p.ndim != 2:
        raise ValueError("short_term_reversal needs a (T, N) price matrix")
    T, N = p.shape
    k = max(1, int(round(N * quantile)))
    pos = np.full(p.shape, np.nan)
    for t in range(lookback, T):
        r = p[t] / p[t - lookback] - 1.0
        order = np.argsort(r)
        w = np.zeros(N)
        w[order[:k]] = 0.5 / k
        w[order[-k:]] = -0.5 / k
        pos[t] = w
    return pos


def ou_fit(log_prices) -> tuple[float, float, float]:
    """Fit a discrete Ornstein-Uhlenbeck process by regressing dx_t on x_{t-1}.

    dx_t = a + b * x_{t-1} + e_t  ->  theta = -b, mean = -a / b,
    half-life = ln(2) / theta. Returns (theta, mean, half_life).
    """
    x = _as_float(log_prices)
    dx, xl = np.diff(x), x[:-1]
    X = np.column_stack([np.ones_like(xl), xl])
    a, b = np.linalg.lstsq(X, dx, rcond=None)[0]
    theta = -b
    mean = -a / b if b != 0 else float(np.mean(x))
    hl = np.log(2) / theta if theta > 0 else np.inf
    return float(theta), float(mean), float(hl)


def ou_reversion(prices, window: int = 120, entry: float = 1.0, max_half_life: float = 30.0) -> np.ndarray:
    """10 Ornstein-Uhlenbeck reversion.

    Re-fit an OU model on the last `window` log prices every bar. Trade back toward
    the fitted mean when the deviation exceeds `entry` standard deviations, but
    only while the estimated half-life is short enough to be worth waiting for.
    """
    x = np.log(_as_float(prices))
    pos = np.full(x.shape, np.nan)
    for t in range(window, len(x)):
        w = x[t - window + 1 : t + 1]
        theta, mean, hl = ou_fit(w)
        if not np.isfinite(hl) or hl > max_half_life:
            pos[t] = 0.0
            continue
        resid = np.diff(w) + theta * (w[:-1] - mean)
        sd_eq = np.std(resid, ddof=1) / np.sqrt(max(1e-12, 2 * theta - theta**2))
        dev = (x[t] - mean) / sd_eq if sd_eq > 0 else 0.0
        pos[t] = -np.clip(dev / entry, -1, 1) if abs(dev) > entry * 0.5 else 0.0
    return pos

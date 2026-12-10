"""Family 4 - Cross-sectional factors: rank many assets, buy the top, short the bottom."""
from __future__ import annotations

import numpy as np

from .core import _as_float, log_returns

__all__ = ["rank_long_short", "xs_momentum", "low_volatility", "betting_against_beta", "factor_long_short", "residual_momentum"]


def rank_long_short(scores, quantile: float = 0.2) -> np.ndarray:
    """Turn one row of scores into dollar-neutral weights: +0.5 split over the top
    quantile, -0.5 split over the bottom quantile. NaN scores are left out."""
    s = _as_float(scores)
    ok = np.where(np.isfinite(s))[0]
    w = np.zeros_like(s)
    if len(ok) < 2:
        return w
    k = max(1, int(round(len(ok) * quantile)))
    order = ok[np.argsort(s[ok])]
    w[order[-k:]] = 0.5 / k
    w[order[:k]] = -0.5 / k
    return w


def xs_momentum(prices, lookback: int = 252, skip: int = 21, quantile: float = 0.2) -> np.ndarray:
    """16 Cross-sectional momentum (the "12-1" factor).

    score_i = P_{t-skip,i} / P_{t-lookback,i} - 1. Long the top quantile, short the bottom.
    """
    p = _as_float(prices)
    pos = np.full(p.shape, np.nan)
    for t in range(lookback, len(p)):
        pos[t] = rank_long_short(p[t - skip] / p[t - lookback] - 1.0, quantile)
    return pos


def low_volatility(prices, window: int = 63, quantile: float = 0.2, beta_neutral: bool = True) -> np.ndarray:
    """17 Low-volatility anomaly.

    Long the calmest assets and short the most volatile. With beta_neutral=True the
    short leg is scaled down by the volatility ratio so both legs carry similar risk.
    """
    p = _as_float(prices)
    r = log_returns(p)
    pos = np.full(p.shape, np.nan)
    for t in range(window, len(p)):
        vol = r[t - window + 1 : t + 1].std(axis=0, ddof=1)
        w = rank_long_short(-vol, quantile)
        if beta_neutral:
            lv, hv = vol[w > 0].mean(), vol[w < 0].mean()
            w[w < 0] *= lv / hv if hv > 0 else 1.0
            w /= np.abs(w).sum()
        pos[t] = w
    return pos


def betting_against_beta(prices, market, window: int = 252, quantile: float = 0.3) -> np.ndarray:
    """18 Betting against beta (BAB).

    Estimate each asset's beta to the market. Buy low-beta, sell high-beta, and lever
    each leg to a beta of 1 so the portfolio is market neutral:
    w_long ~ 1 / beta_L, w_short ~ 1 / beta_H.
    """
    p = _as_float(prices)
    r = log_returns(p)
    m = log_returns(_as_float(market))
    pos = np.full(p.shape, np.nan)
    N = p.shape[1]
    k = max(1, int(round(N * quantile)))
    for t in range(window, len(p)):
        mw, rw = m[t - window + 1 : t + 1], r[t - window + 1 : t + 1]
        mc = mw - mw.mean()
        b = (mc @ (rw - rw.mean(axis=0))) / (mc @ mc)
        order = np.argsort(b)
        lo, hi = order[:k], order[-k:]
        w = np.zeros(N)
        bl, bh = b[lo].mean(), b[hi].mean()
        w[lo] = (1.0 / bl) / k if bl > 0 else 0.0
        w[hi] = -(1.0 / bh) / k if bh > 0 else 0.0
        g = np.abs(w).sum()
        pos[t] = w / g if g > 0 else 0.0
    return pos


def factor_long_short(scores, quantile: float = 0.2, rebalance: int = 21) -> np.ndarray:
    """19 Generic factor portfolio (value, quality, carry, sentiment...).

    You bring a (T, N) matrix of scores known at each bar (higher = better). The
    portfolio rebuilds every `rebalance` bars: long the top quantile, short the bottom.
    """
    s = _as_float(scores)
    pos = np.full(s.shape, np.nan)
    w = None
    for t in range(len(s)):
        if t % rebalance == 0 or w is None:
            w = rank_long_short(s[t], quantile)
        pos[t] = w
    return pos


def residual_momentum(prices, market, window: int = 252, skip: int = 21, quantile: float = 0.2) -> np.ndarray:
    """20 Residual (idiosyncratic) momentum.

    Regress each asset on the market over the window, cumulate the residuals up to
    t-skip, and divide by their volatility. Rank on that score: it keeps the momentum
    that comes from the company itself and drops the part that is just market beta.
    """
    p = _as_float(prices)
    r = log_returns(p)
    m = log_returns(_as_float(market))
    pos = np.full(p.shape, np.nan)
    for t in range(window, len(p)):
        mw, rw = m[t - window + 1 : t + 1], r[t - window + 1 : t + 1]
        # no intercept: the asset's own drift (alpha) stays in the residual, which is the point
        beta = (mw @ rw) / (mw @ mw) if mw @ mw > 0 else np.zeros(rw.shape[1])
        e = rw - np.outer(mw, beta)
        use = e[: len(e) - skip] if skip > 0 else e
        sd = use.std(axis=0, ddof=1)
        score = np.where(sd > 0, use.sum(axis=0) / sd, np.nan)
        pos[t] = rank_long_short(score, quantile)
    return pos

"""Family 3 - Statistical arbitrage: trade the gap between things that should move together."""
from __future__ import annotations

import numpy as np

from .core import _as_float, log_returns, zscore

__all__ = ["hedge_ratio", "pairs_trading", "kalman_pairs", "basket_arb", "pca_stat_arb", "lead_lag", "engle_granger_t"]


def hedge_ratio(y, x) -> float:
    """OLS slope of log(y) on log(x)."""
    ly, lx = np.log(_as_float(y)), np.log(_as_float(x))
    X = np.column_stack([np.ones_like(lx), lx])
    return float(np.linalg.lstsq(X, ly, rcond=None)[0][1])


def engle_granger_t(y, x) -> float:
    """t-stat of the Dickey-Fuller regression on the OLS spread (more negative = more mean-reverting).

    Rough rule: below about -3.4 the pair is cointegrated at the 5% level.
    """
    ly, lx = np.log(_as_float(y)), np.log(_as_float(x))
    X = np.column_stack([np.ones_like(lx), lx])
    c, b = np.linalg.lstsq(X, ly, rcond=None)[0]
    s = ly - c - b * lx
    ds, sl = np.diff(s), s[:-1]
    A = np.column_stack([np.ones_like(sl), sl])
    coef, res, *_ = np.linalg.lstsq(A, ds, rcond=None)
    resid = ds - A @ coef
    s2 = resid @ resid / (len(ds) - 2)
    se = np.sqrt(s2 * np.linalg.inv(A.T @ A)[1, 1])
    return float(coef[1] / se)


def _spread_positions(z, entry, exit):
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


def pairs_trading(y, x, window: int = 120, z_window: int = 30, entry: float = 2.0, exit: float = 0.5) -> np.ndarray:
    """11 Pairs trading with a rolling hedge ratio.

    spread_t = ln y_t - beta_t * ln x_t  (beta from OLS on the last `window` bars)
    z = zscore(spread, z_window); long the spread when z < -entry, short when z > entry.

    Returns positions of shape (T, 2): column 0 = y, column 1 = x, scaled so
    gross exposure is 1 when in a trade.
    """
    ly, lx = np.log(_as_float(y)), np.log(_as_float(x))
    T = len(ly)
    beta = np.full(T, np.nan)
    for t in range(window, T):
        X = np.column_stack([np.ones(window), lx[t - window + 1 : t + 1]])
        beta[t] = np.linalg.lstsq(X, ly[t - window + 1 : t + 1], rcond=None)[0][1]
    spread = ly - beta * lx
    z = np.full(T, np.nan)
    for t in range(window + z_window, T):
        w = ly[t - z_window + 1 : t + 1] - beta[t] * lx[t - z_window + 1 : t + 1]
        sd = w.std(ddof=1)
        z[t] = (spread[t] - w.mean()) / sd if sd > 0 else 0.0
    s = _spread_positions(z, entry, exit)
    gross = 1.0 + np.abs(beta)
    out = np.column_stack([s / gross, -s * beta / gross])
    return out


def kalman_pairs(y, x, delta: float = 1e-7, obs_var: float = 4e-4, entry: float = 1.0, exit: float = 0.2) -> np.ndarray:
    """12 Kalman-filter pairs trading.

    State = [alpha, beta] follows a random walk; observation ln y = alpha + beta ln x + e.
    The filter updates the hedge ratio every bar and gives the forecast error e_t and
    its variance Q_t. Trade the normalised error e_t / sqrt(Q_t) back to zero.
    """
    ly, lx = np.log(_as_float(y)), np.log(_as_float(x))
    T = len(ly)
    theta = np.zeros(2)
    P = np.eye(2)
    Vw = delta / (1 - delta) * np.eye(2)
    z = np.full(T, np.nan)
    betas = np.full(T, np.nan)
    for t in range(T):
        F = np.array([1.0, lx[t]])
        R = P + Vw
        yhat = F @ theta
        Q = F @ R @ F + obs_var
        e = ly[t] - yhat
        K = R @ F / Q
        theta = theta + K * e
        P = R - np.outer(K, F) @ R
        betas[t] = theta[1]
        if t > 30:
            z[t] = e / np.sqrt(Q)
    s = _spread_positions(z, entry, exit)
    gross = 1.0 + np.abs(betas)
    return np.column_stack([s / gross, -s * betas / gross])


def basket_arb(etf, components, weights, window: int = 60, entry: float = 2.0, exit: float = 0.5) -> np.ndarray:
    """13 ETF vs basket arbitrage.

    NAV_t = sum_i w_i * P_{t,i}. Trade the z-score of ln(ETF / NAV): when the ETF is
    rich, short the ETF and buy the basket; when cheap, the opposite.
    Returns (T, 1 + N) positions: column 0 = ETF, columns 1.. = components.
    """
    e = _as_float(etf)
    c = _as_float(components)
    w = _as_float(weights)
    nav = c @ w
    z = zscore(np.log(e / nav), window)
    s = _spread_positions(z, entry, exit)
    comp_w = (c * w) / nav[:, None]
    out = np.column_stack([0.5 * s, -0.5 * s[:, None] * comp_w])
    return out


def pca_stat_arb(prices, window: int = 120, n_factors: int = 1, entry: float = 1.25, exit: float = 0.5) -> np.ndarray:
    """14 PCA residual statistical arbitrage.

    Remove the first `n_factors` principal components from each asset's returns over
    the last `window` bars, cumulate the residual, and trade its z-score back to zero
    (buy the laggards, sell the leaders). Dollar neutral, gross exposure 1.
    """
    p = _as_float(prices)
    r = log_returns(p)
    T, N = r.shape
    pos = np.full(p.shape, np.nan)
    state = np.zeros(N)
    for t in range(window, T):
        R = r[t - window + 1 : t + 1]
        Rc = R - R.mean(axis=0)
        _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
        V = Vt[:n_factors].T
        resid = Rc - Rc @ V @ V.T
        cum = np.cumsum(resid, axis=0)
        sd = cum.std(axis=0, ddof=1)
        s = np.where(sd > 0, (cum[-1] - cum.mean(axis=0)) / sd, 0.0)
        for i in range(N):
            if state[i] == 0 and s[i] > entry:
                state[i] = -1.0
            elif state[i] == 0 and s[i] < -entry:
                state[i] = 1.0
            elif state[i] != 0 and abs(s[i]) < exit:
                state[i] = 0.0
        w = state - state.mean()
        g = np.abs(w).sum()
        pos[t] = w / g if g > 0 else 0.0
    return pos


def lead_lag(leader, follower, lag: int = 1, threshold: float = 0.0) -> np.ndarray:
    """15 Lead-lag.

    If the leader's last return over `lag` bars is above +threshold, go long the
    follower; below -threshold, go short. Works only when the follower really
    reacts late (e.g. small caps to large caps, spot to futures, region to region).
    """
    a = _as_float(leader)
    f = _as_float(follower)
    pos = np.full(f.shape, np.nan)
    for t in range(lag, len(f)):
        r = a[t] / a[t - lag] - 1.0
        pos[t] = 1.0 if r > threshold else -1.0 if r < -threshold else 0.0
    return pos

"""Synthetic markets with known behaviour.

Every example and test in this repo runs on these generators, so results are
reproducible and you can check that a strategy does what it claims on a market
where the answer is known in advance. They are teaching tools, not forecasts.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gbm", "trending", "mean_reverting", "cointegrated_pair", "panel", "ohlc", "month_ids"]


def gbm(n: int = 1000, mu: float = 0.05, sigma: float = 0.2, s0: float = 100.0, seed: int = 0, ppy: int = 252):
    """Geometric Brownian motion: a market with no edge for any timing strategy."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / ppy
    z = rng.standard_normal(n - 1)
    lr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(lr)]))


def trending(n: int = 1500, phi: float = 0.15, sigma: float = 0.012, seed: int = 1, s0: float = 100.0, regime: int = 120):
    """Returns with persistent drift regimes: trend followers should win here."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-1.0, 1.0], size=n // regime + 1), regime)[:n] * sigma * phi * 2
    r = drift + sigma * rng.standard_normal(n)
    r[0] = 0.0
    return s0 * np.exp(np.cumsum(r))


def mean_reverting(n: int = 1500, theta: float = 0.08, sigma: float = 0.01, mean: float = 100.0, seed: int = 2):
    """Discrete Ornstein-Uhlenbeck in log price: x_t = x_{t-1} + theta*(m - x_{t-1}) + sigma*e_t."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = np.log(mean)
    m = np.log(mean)
    for t in range(1, n):
        x[t] = x[t - 1] + theta * (m - x[t - 1]) + sigma * rng.standard_normal()
    return np.exp(x)


def cointegrated_pair(n: int = 1500, beta: float = 1.5, theta: float = 0.05, sigma_x: float = 0.01, sigma_s: float = 0.006, seed: int = 3):
    """Two log prices tied together: y = beta * x + s, where the spread s mean-reverts."""
    rng = np.random.default_rng(seed)
    lx = np.log(50.0) + np.cumsum(sigma_x * rng.standard_normal(n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = s[t - 1] - theta * s[t - 1] + sigma_s * rng.standard_normal()
    ly = 0.5 + beta * lx + s
    return np.exp(ly), np.exp(lx)


def panel(n: int = 1500, k: int = 20, beta_spread: float = 0.6, momentum: float = 0.0, reversal: float = 0.0,
          vol_spread: float = 0.5, market_vol: float = 0.01, idio_vol: float = 0.012, seed: int = 4):
    """A cross-section of k assets driven by one market factor plus idiosyncratic noise.

    momentum > 0 makes recent idiosyncratic winners keep winning; reversal > 0 makes
    them give back gains next bar. Returns (prices (n, k), market prices (n,), betas (k,)).
    """
    rng = np.random.default_rng(seed)
    betas = 1.0 + beta_spread * np.linspace(-1, 1, k)
    vols = idio_vol * (1.0 + vol_spread * np.linspace(-1, 1, k))
    mret = market_vol * rng.standard_normal(n) + 0.0002
    e = np.zeros((n, k))
    trend = np.zeros(k)
    for t in range(1, n):
        shock = vols * rng.standard_normal(k)
        trend = 0.98 * trend + 0.02 * shock
        e[t] = shock + momentum * trend * 5 - reversal * e[t - 1]
    r = mret[:, None] * betas[None, :] + e
    r[0] = 0.0
    mret[0] = 0.0
    return 100 * np.exp(np.cumsum(r, axis=0)), 100 * np.exp(np.cumsum(mret)), betas


def ohlc(close, seed: int = 5, spread: float = 0.006):
    """Build plausible high/low/open around a close series."""
    rng = np.random.default_rng(seed)
    c = np.asarray(close, float)
    o = np.concatenate([[c[0]], c[:-1]])
    wig = np.abs(rng.standard_normal(len(c))) * spread * c
    h = np.maximum(o, c) + wig
    l = np.minimum(o, c) - wig * rng.uniform(0.3, 1.0, len(c))
    return o, h, l, c


def month_ids(n: int, days_per_month: int = 21):
    """Integer month label for each bar, assuming a fixed number of trading days per month."""
    return np.arange(n) // days_per_month

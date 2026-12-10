"""Core tools shared by every strategy: indicators, a vectorised backtester and metrics.

Conventions used across the package
-----------------------------------
* Prices are numpy arrays. One asset -> shape (T,). Many assets -> shape (T, N).
* A strategy returns *target positions* with the same shape as its prices.
  A position decided at the close of bar t is held during bar t+1.
  The backtester applies that one-bar lag for you, so no strategy can trade
  on a price it has not seen yet.
* Positions are fractions of capital: +1 = 100% long, -1 = 100% short.
* NaN is used during warm-up and is treated as a flat (0) position.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "returns", "log_returns", "sma", "ema", "rolling_std", "rolling_max", "rolling_min",
    "zscore", "rsi", "atr", "true_range", "efficiency_ratio", "rolling_beta",
    "backtest", "sharpe", "sortino", "max_drawdown", "cagr", "annual_vol", "turnover",
    "hit_rate", "calmar", "summary",
]


# ----------------------------------------------------------------------------- helpers
def _as_float(a) -> np.ndarray:
    return np.asarray(a, dtype=float)


def returns(prices) -> np.ndarray:
    """Simple returns r_t = P_t / P_{t-1} - 1. The first row is 0."""
    p = _as_float(prices)
    r = np.zeros_like(p)
    r[1:] = p[1:] / p[:-1] - 1.0
    return r


def log_returns(prices) -> np.ndarray:
    """Log returns ln(P_t / P_{t-1}). The first row is 0."""
    p = _as_float(prices)
    r = np.zeros_like(p)
    r[1:] = np.log(p[1:] / p[:-1])
    return r


def _rolling(x: np.ndarray, n: int, fn) -> np.ndarray:
    x = _as_float(x)
    out = np.full(x.shape, np.nan)
    if n <= 0 or len(x) < n:
        return out
    for t in range(n - 1, len(x)):
        out[t] = fn(x[t - n + 1 : t + 1])
    return out


def sma(x, n: int) -> np.ndarray:
    """Simple moving average over the last n values (inclusive of t)."""
    x = _as_float(x)
    out = np.full(x.shape, np.nan)
    if len(x) < n:
        return out
    c = np.cumsum(np.insert(x, 0, 0.0, axis=0), axis=0)
    out[n - 1 :] = (c[n:] - c[:-n]) / n
    return out


def ema(x, n: int) -> np.ndarray:
    """Exponential moving average with alpha = 2 / (n + 1), seeded with x[0]."""
    x = _as_float(x)
    a = 2.0 / (n + 1.0)
    out = np.empty_like(x)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = a * x[t] + (1 - a) * out[t - 1]
    return out


def rolling_std(x, n: int) -> np.ndarray:
    """Sample standard deviation over the last n values."""
    return _rolling(x, n, lambda w: np.std(w, axis=0, ddof=1))


def rolling_max(x, n: int) -> np.ndarray:
    return _rolling(x, n, lambda w: np.max(w, axis=0))


def rolling_min(x, n: int) -> np.ndarray:
    return _rolling(x, n, lambda w: np.min(w, axis=0))


def zscore(x, n: int) -> np.ndarray:
    """(x_t - mean of last n) / std of last n."""
    x = _as_float(x)
    m, s = sma(x, n), rolling_std(x, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x - m) / s


def rsi(prices, n: int = 14) -> np.ndarray:
    """Wilder's RSI in [0, 100]."""
    p = _as_float(prices)
    d = np.diff(p, prepend=p[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    out = np.full(p.shape, np.nan)
    if len(p) <= n:
        return out
    au, ad = up[1 : n + 1].mean(), dn[1 : n + 1].mean()
    for t in range(n, len(p)):
        if t > n:
            au = (au * (n - 1) + up[t]) / n
            ad = (ad * (n - 1) + dn[t]) / n
        out[t] = 100.0 if ad == 0 else 100.0 - 100.0 / (1.0 + au / ad)
    return out


def true_range(high, low, close) -> np.ndarray:
    h, l, c = _as_float(high), _as_float(low), _as_float(close)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    return np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])


def atr(high, low, close, n: int = 14) -> np.ndarray:
    """Average true range (simple average of the true range)."""
    return sma(true_range(high, low, close), n)


def efficiency_ratio(prices, n: int = 15) -> np.ndarray:
    """Kaufman efficiency ratio: |P_t - P_{t-n}| / sum |dP| over n bars. 1 = straight line, 0 = noise."""
    p = _as_float(prices)
    out = np.full(p.shape, np.nan)
    ad = np.abs(np.diff(p, prepend=p[0]))
    for t in range(n, len(p)):
        path = ad[t - n + 1 : t + 1].sum()
        out[t] = abs(p[t] - p[t - n]) / path if path > 0 else 0.0
    return out


def rolling_beta(asset_ret, market_ret, n: int) -> np.ndarray:
    """Rolling OLS beta of asset returns on market returns. Works for (T,) or (T, N) assets."""
    a, m = _as_float(asset_ret), _as_float(market_ret)
    out = np.full(a.shape, np.nan)
    for t in range(n - 1, len(m)):
        mw = m[t - n + 1 : t + 1]
        aw = a[t - n + 1 : t + 1]
        vm = np.var(mw, ddof=1)
        if vm > 0:
            mc = mw - mw.mean()
            out[t] = (mc @ (aw - aw.mean(axis=0))) / ((len(mw) - 1) * vm)
    return out


# ----------------------------------------------------------------------------- backtest
def backtest(prices, positions, cost_bps: float = 0.0, periods_per_year: int = 252) -> dict:
    """Vectorised backtest with a one-bar execution lag and linear costs.

    pnl_t = sum_i pos_{t-1,i} * r_{t,i}  -  cost * sum_i |pos_{t,i} - pos_{t-1,i}|

    The cost is charged when the position changes (at the close of t), so a
    strategy that flips every bar pays for every flip.

    Returns a dict with the per-bar net returns, the equity curve and summary metrics.
    """
    p = _as_float(prices)
    pos = np.nan_to_num(_as_float(positions), nan=0.0)
    if pos.shape != p.shape:
        raise ValueError(f"positions shape {pos.shape} must match prices shape {p.shape}")
    r = returns(p)
    held = np.zeros_like(pos)
    held[1:] = pos[:-1]
    gross = held * r
    trades = np.abs(np.diff(pos, axis=0, prepend=np.zeros_like(pos[:1])))
    cost = trades * cost_bps / 1e4
    if p.ndim == 2:
        gross, cost = gross.sum(axis=1), cost.sum(axis=1)
        trades = trades.sum(axis=1)
    net = gross - cost
    equity = np.cumprod(1.0 + net)
    return {
        "returns": net,
        "gross": gross,
        "costs": cost,
        "equity": equity,
        "turnover": float(trades.sum() / max(1, len(net)) * periods_per_year),
        **summary(net, periods_per_year),
    }


# ----------------------------------------------------------------------------- metrics
def sharpe(r, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio (risk-free rate = 0)."""
    r = _as_float(r)
    s = r.std(ddof=1)
    return 0.0 if s == 0 or not np.isfinite(s) else float(r.mean() / s * np.sqrt(periods_per_year))


def sortino(r, periods_per_year: int = 252) -> float:
    """Annualised Sortino ratio: mean over downside deviation."""
    r = _as_float(r)
    dd = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return 0.0 if dd == 0 else float(r.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(equity) -> float:
    """Largest peak-to-trough fall of an equity curve, as a negative fraction."""
    e = _as_float(equity)
    peak = np.maximum.accumulate(e)
    return float((e / peak - 1.0).min())


def cagr(equity, periods_per_year: int = 252) -> float:
    e = _as_float(equity)
    years = len(e) / periods_per_year
    return 0.0 if years <= 0 or e[-1] <= 0 else float(e[-1] ** (1.0 / years) - 1.0)


def annual_vol(r, periods_per_year: int = 252) -> float:
    return float(_as_float(r).std(ddof=1) * np.sqrt(periods_per_year))


def turnover(positions, periods_per_year: int = 252) -> float:
    """Average absolute position change per year."""
    pos = np.nan_to_num(_as_float(positions))
    d = np.abs(np.diff(pos, axis=0))
    if d.ndim == 2:
        d = d.sum(axis=1)
    return float(d.mean() * periods_per_year) if len(d) else 0.0


def hit_rate(r) -> float:
    """Share of non-zero bars that made money."""
    r = _as_float(r)
    nz = r[r != 0]
    return float((nz > 0).mean()) if len(nz) else 0.0


def calmar(r, periods_per_year: int = 252) -> float:
    eq = np.cumprod(1.0 + _as_float(r))
    mdd = max_drawdown(eq)
    return 0.0 if mdd == 0 else float(cagr(eq, periods_per_year) / abs(mdd))


def summary(r, periods_per_year: int = 252) -> dict:
    eq = np.cumprod(1.0 + _as_float(r))
    return {
        "total_return": float(eq[-1] - 1.0),
        "cagr": cagr(eq, periods_per_year),
        "vol": annual_vol(r, periods_per_year),
        "sharpe": sharpe(r, periods_per_year),
        "sortino": sortino(r, periods_per_year),
        "max_drawdown": max_drawdown(eq),
        "calmar": calmar(r, periods_per_year),
        "hit_rate": hit_rate(r),
    }

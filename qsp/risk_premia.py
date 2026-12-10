"""Family 5 - Risk premia and sizing: get paid for carrying risk others don't want, in the right size."""
from __future__ import annotations

import numpy as np

from .core import _as_float, log_returns

__all__ = ["vol_targeting", "risk_parity", "carry", "variance_risk_premium", "term_structure"]


def vol_targeting(positions, prices, target_vol: float = 0.10, window: int = 20,
                  periods_per_year: int = 252, max_leverage: float = 3.0) -> np.ndarray:
    """21 Volatility targeting.

    scale_t = target_vol / realised_vol_t, capped at max_leverage.
    Multiply any single-asset position series by that scale so the strategy runs
    at roughly constant risk: smaller when markets are wild, bigger when calm.
    """
    pos = _as_float(positions)
    r = log_returns(_as_float(prices))
    out = np.full(pos.shape, np.nan)
    for t in range(window, len(r)):
        vol = r[t - window + 1 : t + 1].std(ddof=1) * np.sqrt(periods_per_year)
        if vol > 0 and np.isfinite(pos[t]):
            out[t] = pos[t] * min(max_leverage, target_vol / vol)
    return out


def risk_parity(prices, window: int = 63) -> np.ndarray:
    """22 Naive risk parity (inverse volatility).

    w_i = (1 / sigma_i) / sum_j (1 / sigma_j). Each asset contributes about the same
    risk instead of the same dollars. Long only, weights sum to 1.
    """
    p = _as_float(prices)
    r = log_returns(p)
    pos = np.full(p.shape, np.nan)
    for t in range(window, len(p)):
        vol = r[t - window + 1 : t + 1].std(axis=0, ddof=1)
        inv = np.where(vol > 0, 1.0 / vol, 0.0)
        pos[t] = inv / inv.sum() if inv.sum() > 0 else 0.0
    return pos


def carry(carry_scores, quantile: float = 0.3) -> np.ndarray:
    """23 Carry.

    carry_{t,i} = what you earn if prices don't move: futures roll yield
    (F_near - F_far) / F_far, interest-rate differential for FX, dividend or funding
    yield for perps. Long the highest carry, short the lowest, dollar neutral.
    """
    c = _as_float(carry_scores)
    pos = np.full(c.shape, np.nan)
    N = c.shape[1]
    k = max(1, int(round(N * quantile)))
    for t in range(len(c)):
        if np.any(~np.isfinite(c[t])):
            continue
        order = np.argsort(c[t])
        w = np.zeros(N)
        w[order[-k:]] = 0.5 / k
        w[order[:k]] = -0.5 / k
        pos[t] = w
    return pos


def variance_risk_premium(implied_vol, prices, window: int = 21, margin: float = 0.02,
                          periods_per_year: int = 252) -> np.ndarray:
    """24 Variance risk premium.

    VRP_t = implied vol - realised vol. Options usually price more volatility than
    actually shows up. Signal -1 = sell volatility (short options / short variance)
    when implied exceeds realised by more than `margin`; 0 = stay out.
    The signal is about volatility exposure, not the direction of the underlying.
    """
    iv = _as_float(implied_vol)
    r = log_returns(_as_float(prices))
    out = np.full(iv.shape, np.nan)
    for t in range(window, len(r)):
        rv = r[t - window + 1 : t + 1].std(ddof=1) * np.sqrt(periods_per_year)
        out[t] = -1.0 if iv[t] - rv > margin else 0.0
    return out


def term_structure(front, second, threshold: float = 0.0) -> np.ndarray:
    """25 Futures term structure (contango / backwardation).

    slope_t = second / front - 1. In contango (slope > threshold) a long-dated holder
    loses roll yield, so short the front contract; in backwardation go long.
    Applied to volatility futures this is the classic "short vol in contango" trade.
    """
    f, s = _as_float(front), _as_float(second)
    slope = s / f - 1.0
    return np.where(slope > threshold, -1.0, np.where(slope < -threshold, 1.0, 0.0))

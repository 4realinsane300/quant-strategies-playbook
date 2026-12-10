"""quant-strategies-playbook: 30 quant trading strategies with formula, logic, code and tests.

    import qsp
    prices = qsp.data.trending()
    pos = qsp.ts_momentum(prices)
    print(qsp.backtest(prices, pos, cost_bps=5)["sharpe"])
"""
from . import core, data
from .core import backtest, summary, sharpe, max_drawdown, cagr
from .trend import ts_momentum, ma_crossover, donchian_breakout, macd_trend, dual_momentum
from .mean_reversion import zscore_reversion, bollinger_fade, rsi_reversion, short_term_reversal, ou_reversion, ou_fit
from .stat_arb import pairs_trading, kalman_pairs, basket_arb, pca_stat_arb, lead_lag, hedge_ratio, engle_granger_t
from .cross_section import xs_momentum, low_volatility, betting_against_beta, factor_long_short, residual_momentum, rank_long_short
from .risk_premia import vol_targeting, risk_parity, carry, variance_risk_premium, term_structure
from .regime import efficiency_regime, atr_breakout, turn_of_month, kelly_sizing, ensemble_vote

__version__ = "1.0.0"

STRATEGIES = [
    ts_momentum, ma_crossover, donchian_breakout, macd_trend, dual_momentum,
    zscore_reversion, bollinger_fade, rsi_reversion, short_term_reversal, ou_reversion,
    pairs_trading, kalman_pairs, basket_arb, pca_stat_arb, lead_lag,
    xs_momentum, low_volatility, betting_against_beta, factor_long_short, residual_momentum,
    vol_targeting, risk_parity, carry, variance_risk_premium, term_structure,
    efficiency_regime, atr_breakout, turn_of_month, kelly_sizing, ensemble_vote,
]

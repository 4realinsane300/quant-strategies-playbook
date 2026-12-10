"""Run a few strategies on synthetic markets and compare them after costs.

    python examples/quickstart.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import qsp  # noqa: E402
from qsp import data  # noqa: E402

trend, chop = data.trending(), data.mean_reverting()

tests = {
    "MA crossover on a trending market": (trend, qsp.ma_crossover(trend, 20, 100)),
    "MA crossover on a choppy market": (chop, qsp.ma_crossover(chop, 20, 100)),
    "Bollinger fade on a choppy market": (chop, qsp.bollinger_fade(chop)),
    "Bollinger fade on a trending market": (trend, qsp.bollinger_fade(trend)),
    "Regime switch on a trending market": (trend, qsp.efficiency_regime(trend)),
    "Regime switch on a choppy market": (chop, qsp.efficiency_regime(chop)),
}

print(f"{'strategy':40s} {'sharpe':>7s} {'max dd':>8s}")
for name, (p, pos) in tests.items():
    bt = qsp.backtest(p, pos, cost_bps=5)
    print(f"{name:40s} {bt['sharpe']:7.2f} {bt['max_drawdown']*100:7.1f}%")
print("\nThe lesson: no strategy wins everywhere. Match the strategy to the market, then test it on data it has never seen.")

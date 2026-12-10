# Family 6 · Regime, timing & glue (26–30)

> Know when to switch, when to size up and how to combine signals.

26. [Efficiency-ratio regime switch](#26-efficiency-ratio-regime-switch)
27. [ATR volatility breakout](#27-atr-volatility-breakout)
28. [Turn-of-the-month effect](#28-turn-of-the-month-effect)
29. [Fractional Kelly sizing](#29-fractional-kelly-sizing)
30. [Ensemble vote](#30-ensemble-vote)

---

## 26. Efficiency-ratio regime switch

$$
\text{ER}_t = \frac{|P_t - P_{t-n}|}{\sum_{j=0}^{n-1}|P_{t-j} - P_{t-j-1}|}
$$

**In plain English.** Measure how straight the recent path is. Straight (high ER): follow the trend. Zig-zag (low ER): fade the extremes. One strategy, two modes.

**Where it makes money.** Markets that alternate between trending and ranging. You avoid running a trend system in chop and a reversion system in a trend.

**Where it breaks.** Regime detection always lags. Right after a switch the strategy is in the wrong mode, and a threshold tuned on the past may not fit the future.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.efficiency_regime(p, n=15, threshold=0.3)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> A price goes from 100 to 110 in 10 bars, moving up 1 every bar. What is ER? What if it went up 2, down 1 alternately to the same point?</summary>

Straight line: ER = 10 / 10 = 1. Zig-zag: the path length is larger (for the same net move of 10 it travels 30), so ER = 10 / 30, about 0.33.

</details>

Code: [`qsp/regime.py`](../qsp/regime.py) · function `qsp.efficiency_regime`

---

## 27. ATR volatility breakout

$$
\text{long if } P_t > \text{SMA}_{20} + 2\,\text{ATR}_{20},\quad \text{short if } P_t < \text{SMA}_{20} - 2\,\text{ATR}_{20}
$$

**In plain English.** A move bigger than twice the normal daily range is unusual. Ride it until price returns to its average.

**Where it makes money.** Volatility expansion after quiet periods: news, earnings, macro releases. The channel adapts to the market's own noise level.

**Where it breaks.** News spikes that fully reverse the same day, and gaps that open far beyond the band so the entry is already late.

```python
import numpy as np, qsp
from qsp import data
o, h, l, c = data.ohlc(data.trending())
pos = qsp.atr_breakout(h, l, c, n=20, k=2)
p = c
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why use ATR instead of standard deviation of closes to size the band?</summary>

ATR includes intraday highs, lows and gaps, so it captures the range traders actually experience, not just close-to-close moves.

</details>

Code: [`qsp/regime.py`](../qsp/regime.py) · function `qsp.atr_breakout`

---

## 28. Turn-of-the-month effect

$$
w_t = 1 \text{ if } t \in \{\text{last day of month}\} \cup \{\text{first 3 days}\},\ \text{else } 0
$$

**In plain English.** Hold stocks only from the last trading day of each month to the third trading day of the next. Sit in cash the rest of the time.

**Where it makes money.** Predictable cash flows: salaries, pension contributions and fund rebalancing arrive around month-end and get invested.

**Where it breaks.** Calendar effects are easy to find by data mining and can fade once widely known. Out of market most days means missing big rallies.

```python
import numpy as np, qsp
from qsp import data
p = data.gbm(1260)
pos = qsp.turn_of_month(data.month_ids(len(p)))
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> You test 31 day-of-month windows and one has a t-stat of 2.5. Should you trust it?</summary>

Not by itself. With 31 tries, a t-stat near 2.5 is expected by chance. Adjust for multiple testing and require an economic reason, like the cash-flow story here.

</details>

Code: [`qsp/regime.py`](../qsp/regime.py) · function `qsp.turn_of_month`

---

## 29. Fractional Kelly sizing

$$
f^* = \frac{\mu}{\sigma^2},\quad w_t = \operatorname{clip}(c \cdot f^*_t,\ 0,\ L_{\max}) \cdot s_t,\ c = \tfrac12
$$

**In plain English.** Size a strategy by its own recent edge divided by its variance (the Kelly fraction), but only bet half of it, and never more than a cap.

**Where it makes money.** Maximises long-run growth when the edge is real. Half Kelly keeps about three quarters of the growth with about half the volatility.

**Where it breaks.** Estimated edges are noisy and usually overstated. Full Kelly on a wrong estimate is a fast route to ruin, which is why the fraction and the cap exist.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
sig = qsp.ma_crossover(p, 20, 100)
pos = qsp.kelly_sizing(sig, p, window=252, fraction=0.5)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> A strategy has mean return 10% and volatility 20% a year. What is the full Kelly leverage?</summary>

f* = 0.10 / 0.20^2 = 2.5x. Half Kelly would be 1.25x.

</details>

Code: [`qsp/regime.py`](../qsp/regime.py) · function `qsp.kelly_sizing`

---

## 30. Ensemble vote

$$
\bar s_t = \sum_k w_k s_{k,t},\quad w_t = \bar s_t \cdot \mathbb{1}\{|\bar s_t| > \tau\}
$$

**In plain English.** Run several strategies and combine their positions. Trade only when enough of them agree. Diversifying across signals is the closest thing to a free lunch in quant.

**Where it makes money.** Signals that are each weak but not correlated. Averaging N independent signals cuts noise by about the square root of N.

**Where it breaks.** Signals that look different but share the same hidden driver (three trend rules are one trend rule). Check correlations, not names.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.ensemble_vote(qsp.ts_momentum(p), qsp.ma_crossover(p), qsp.macd_trend(p), threshold=0.3)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Two strategies each have Sharpe 1 and correlation 0. What is the Sharpe of a 50/50 mix?</summary>

sqrt(2), about 1.41. Equal-weighting two uncorrelated return streams with the same Sharpe raises the Sharpe by the square root of 2.

</details>

Code: [`qsp/regime.py`](../qsp/regime.py) · function `qsp.ensemble_vote`

---

[← Risk premia & sizing](05-risk-premia.md) · [README →](../README.md)

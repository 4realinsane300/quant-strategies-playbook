# Family 1 · Trend following (01–05)

> Buy what is going up, sell what is going down, and let winners run.

01. [Time-series momentum](#01-time-series-momentum)
02. [Moving-average crossover](#02-moving-average-crossover)
03. [Donchian breakout](#03-donchian-breakout)
04. [MACD trend](#04-macd-trend)
05. [Dual momentum](#05-dual-momentum)

---

## 01. Time-series momentum

$$
s_t = \operatorname{sign}\left(\frac{P_{t-21}}{P_{t-252}} - 1\right)
$$

**In plain English.** If an asset went up over the last year (skipping the last month), own it. If it went down, short it.

**Where it makes money.** Big, slow macro trends in futures, FX and bonds: the 2008 crash, the 2014 oil collapse, the 2022 rate shock. It tends to make money exactly when stock portfolios are in pain.

**Where it breaks.** Sharp V-shaped reversals and long sideways years. It buys late and sells late by design, so the first part of every new trend is a loss.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.ts_momentum(p, lookback=252, skip=21)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why skip the most recent month when measuring momentum?</summary>

Over very short horizons returns tend to reverse (liquidity and overreaction effects). Including the last month mixes a reversal signal into a momentum signal and weakens it.

</details>

Code: [`qsp/trend.py`](../qsp/trend.py) · function `qsp.ts_momentum`

---

## 02. Moving-average crossover

$$
s_t = \begin{cases} +1 & \text{SMA}_{50} > \text{SMA}_{200} \\ -1 & \text{otherwise} \end{cases}
$$

**In plain English.** When the fast average is above the slow average the trend is up, so be long. When it crosses below, flip short.

**Where it makes money.** Persistent trends in liquid markets. The 50/200 cross keeps you out of most of a long bear market.

**Where it breaks.** Choppy, range-bound markets produce whipsaws: buy high, sell low, repeat, paying fees each time.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.ma_crossover(p, fast=50, slow=200)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> A 50/200 crossover and 12-month momentum often agree. Why are they not the same signal?</summary>

A moving average weights every price in the window, while momentum only compares two points. The crossover reacts to the shape of the path, so it can flip while the 12-month return is still positive.

</details>

Code: [`qsp/trend.py`](../qsp/trend.py) · function `qsp.ma_crossover`

---

## 03. Donchian breakout

$$
\text{long if } P_t > \max_{55}(P_{t-1..t-55}),\quad \text{exit if } P_t < \min_{20}(P_{t-1..t-20})
$$

**In plain English.** Buy when price makes a new 55-day high, get out when it makes a new 20-day low. The original turtle trading rule.

**Where it makes money.** Breakouts into new territory where nobody is holding at a loss and supply is thin. Commodities and currencies are its home turf.

**Where it breaks.** False breakouts: price pokes above the high, triggers everyone's stops and falls back. Win rate is low (often under 40%), so it lives on a few huge winners.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.donchian_breakout(p, entry=55, exit=20)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why use a shorter window for the exit than for the entry?</summary>

To be slow to get in and fast to get out. The asymmetric exit protects open profit and cuts losers sooner, which shapes the payoff into many small losses and a few large wins.

</details>

Code: [`qsp/trend.py`](../qsp/trend.py) · function `qsp.donchian_breakout`

---

## 04. MACD trend

$$
\text{MACD}_t = \text{EMA}_{12} - \text{EMA}_{26},\quad s_t = \operatorname{sign}(\text{MACD}_t - \text{EMA}_9(\text{MACD})_t)
$$

**In plain English.** Measures whether the short-term trend is accelerating or slowing. Long while it accelerates up, short while it accelerates down.

**Where it makes money.** Medium-term swings where momentum builds for weeks. Exponential averages react faster than simple ones.

**Where it breaks.** Flat markets produce constant flips. On its own it trades too often; it works best as a filter on top of a slower trend signal.

```python
import numpy as np, qsp
from qsp import data
p = data.trending()
pos = qsp.macd_trend(p)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why does an EMA react faster than an SMA of the same length?</summary>

An EMA gives exponentially more weight to recent prices, while an SMA weights every price in the window equally, so new information moves an EMA more.

</details>

Code: [`qsp/trend.py`](../qsp/trend.py) · function `qsp.macd_trend`

---

## 05. Dual momentum

$$
i^* = \arg\max_i R_{i,12m},\quad \text{hold } i^* \text{ only if } R_{i^*,12m} > 0 \text{ else cash}
$$

**In plain English.** Pick the asset with the best 12-month return (relative momentum), but only buy it if that return is positive (absolute momentum). Otherwise sit in cash.

**Where it makes money.** Rotating between stocks, international stocks and bonds. The absolute filter sidesteps most of a deep bear market.

**Where it breaks.** Fast crashes that happen inside a single rebalance period, and markets where the leader keeps changing every month.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel(k=5, momentum=1.0)
pos = qsp.dual_momentum(P, lookback=252)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> What does the absolute momentum filter buy you that relative momentum cannot?</summary>

Relative momentum always holds something, even if everything is falling. The absolute filter lets the strategy go to cash, which is what cuts the drawdown.

</details>

Code: [`qsp/trend.py`](../qsp/trend.py) · function `qsp.dual_momentum`

---

[← README](../README.md) · [Mean reversion →](02-mean-reversion.md)

# Family 2 · Mean reversion (06–10)

> Fade moves that went too far, too fast, and wait for the snap back.

06. [Z-score reversion](#06-z-score-reversion)
07. [Bollinger band fade](#07-bollinger-band-fade)
08. [RSI reversion](#08-rsi-reversion)
09. [Short-term reversal](#09-short-term-reversal)
10. [Ornstein-Uhlenbeck reversion](#10-ornstein-uhlenbeck-reversion)

---

## 06. Z-score reversion

$$
z_t = \frac{P_t - \mu_{20}}{\sigma_{20}},\quad \text{short if } z_t > 2,\ \text{long if } z_t < -2,\ \text{flat if } |z_t| < 0.5
$$

**In plain English.** Measure how many standard deviations price is from its recent average. Bet on the snap back from extremes, exit near the mean.

**Where it makes money.** Range-bound markets, spreads and anything with a natural anchor (fair value, a peg, an index level).

**Where it breaks.** A real breakout. A 2-sigma move is the start of every trend, and this strategy will be short the whole way up.

```python
import numpy as np, qsp
from qsp import data
p = data.mean_reverting()
pos = qsp.zscore_reversion(p, window=20, entry=2, exit=0.5)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why use different entry and exit thresholds?</summary>

Hysteresis. With a single threshold the position flips every time z wiggles around it, paying costs. A wide gap between entry and exit makes each trade cover a meaningful move.

</details>

Code: [`qsp/mean_reversion.py`](../qsp/mean_reversion.py) · function `qsp.zscore_reversion`

---

## 07. Bollinger band fade

$$
\text{bands} = \text{SMA}_{20} \pm 2\sigma_{20},\quad \text{buy below lower, sell above upper, exit at SMA}
$$

**In plain English.** Buy when price closes below the lower band, sell when it closes above the upper band, take profit when it returns to the middle line.

**Where it makes money.** Quiet, mean-reverting markets where the bands are wide enough to pay for costs.

**Where it breaks.** Band walks: in strong trends price can ride the upper band for weeks while the strategy keeps shorting it.

```python
import numpy as np, qsp
from qsp import data
p = data.mean_reverting()
pos = qsp.bollinger_fade(p, window=20, k=2)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> If returns were normal, how often would a close land outside 2-sigma bands?</summary>

About 4.6% of the time (roughly 1 bar in 22). Real markets have fat tails, so it happens more often and the moves outside the band are larger.

</details>

Code: [`qsp/mean_reversion.py`](../qsp/mean_reversion.py) · function `qsp.bollinger_fade`

---

## 08. RSI reversion

$$
\text{RSI} = 100 - \frac{100}{1 + \overline{U}_{14}/\overline{D}_{14}},\quad \text{long} < 30,\ \text{short} > 70
$$

**In plain English.** RSI compares average up moves to average down moves. Below 30 the market is oversold: buy. Above 70 it is overbought: sell. Exit back at 50.

**Where it makes money.** Short pullbacks inside a bigger range, especially on stock indices which tend to bounce after a few down days.

**Where it breaks.** Trends: RSI can stay above 70 for a month in a strong rally. Combine with a trend filter instead of shorting every overbought reading.

```python
import numpy as np, qsp
from qsp import data
p = data.mean_reverting()
pos = qsp.rsi_reversion(p, n=14)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> RSI uses Wilder smoothing. What is its effective half-life for n = 14?</summary>

Wilder smoothing is an EMA with alpha = 1/14, so the half-life is ln(0.5)/ln(13/14), about 9.4 bars.

</details>

Code: [`qsp/mean_reversion.py`](../qsp/mean_reversion.py) · function `qsp.rsi_reversion`

---

## 09. Short-term reversal

$$
w_{i,t} \propto -\operatorname{rank}\left(\frac{P_{i,t}}{P_{i,t-5}} - 1\right),\quad \sum_i w_{i,t} = 0
$$

**In plain English.** Across many stocks, buy last week's biggest losers and short last week's biggest winners, in equal dollar amounts.

**Where it makes money.** Liquidity provision: you are paid for absorbing the selling of people who need to trade now. Works best in large, liquid universes.

**Where it breaks.** Costs. The strategy turns over almost the whole book every week, so a few basis points of slippage can erase the edge. Also crashes when losers keep losing on real news.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel(reversal=0.3)
pos = qsp.short_term_reversal(P, lookback=5)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why is short-term reversal considered a liquidity premium rather than a mispricing?</summary>

The losers are often pushed down by forced or impatient sellers, not by news. Buying from them is a service, and the expected bounce is the fee for that service.

</details>

Code: [`qsp/mean_reversion.py`](../qsp/mean_reversion.py) · function `qsp.short_term_reversal`

---

## 10. Ornstein-Uhlenbeck reversion

$$
dx_t = \theta(\mu - x_t)\,dt + \sigma\,dW_t,\quad t_{1/2} = \frac{\ln 2}{\theta}
$$

**In plain English.** Fit a mean-reverting model to the recent log price, estimate how fast it pulls back (half-life), and only trade when the pull is fast enough to be worth waiting for.

**Where it makes money.** Spreads and assets with a measurable, stable speed of mean reversion. The half-life also tells you how long to hold.

**Where it breaks.** Regime change: the fitted mean moves, theta goes to zero and the half-life becomes infinite. The half-life filter turns the strategy off, which is the point.

```python
import numpy as np, qsp
from qsp import data
p = data.mean_reverting()
print(qsp.ou_fit(np.log(p)))   # theta, mean, half-life
pos = qsp.ou_reversion(p, window=120)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> You regress dx on x_{t-1} and get slope b = -0.05. What is the half-life?</summary>

theta = 0.05, so the half-life is ln 2 / 0.05, about 13.9 bars.

</details>

Code: [`qsp/mean_reversion.py`](../qsp/mean_reversion.py) · function `qsp.ou_reversion`

---

[← Trend following](01-trend.md) · [Statistical arbitrage →](03-stat-arb.md)

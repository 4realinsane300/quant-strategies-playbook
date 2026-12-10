# Family 3 · Statistical arbitrage (11–15)

> Trade the gap between things that should move together.

11. [Pairs trading](#11-pairs-trading)
12. [Kalman-filter pairs](#12-kalman-filter-pairs)
13. [ETF vs basket arbitrage](#13-etf-vs-basket-arbitrage)
14. [PCA residual stat arb](#14-pca-residual-stat-arb)
15. [Lead-lag](#15-lead-lag)

---

## 11. Pairs trading

$$
s_t = \ln y_t - \beta_t \ln x_t,\quad z_t = \frac{s_t - \bar s}{\sigma_s},\quad \text{long spread if } z_t < -2
$$

**In plain English.** Find two assets that move together (two banks, two oil majors). When one gets too expensive relative to the other, short it and buy the cheap one. Close when the gap closes.

**Where it makes money.** Pairs with a real economic link (same industry, same cash flows, dual listings). Market moves cancel out, so the PnL is the gap only.

**Where it breaks.** The link breaks: a merger, a scandal, a new business line. The spread never comes back. Always test cointegration and size small.

```python
import numpy as np, qsp
from qsp import data
y, x = data.cointegrated_pair()
print(qsp.engle_granger_t(y, x))   # below about -3.4 = cointegrated
pos = qsp.pairs_trading(y, x)        # (T, 2)
p = np.column_stack([y, x])
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Correlation of returns is 0.9. Does that make the pair tradable?</summary>

No. Correlation is about daily co-movement; pairs trading needs cointegration, meaning the price spread is stationary. Two assets can be highly correlated and still drift apart forever.

</details>

Code: [`qsp/stat_arb.py`](../qsp/stat_arb.py) · function `qsp.pairs_trading`

---

## 12. Kalman-filter pairs

$$
\ln y_t = \alpha_t + \beta_t \ln x_t + \varepsilon_t,\quad [\alpha,\beta]_t = [\alpha,\beta]_{t-1} + w_t
$$

**In plain English.** Same idea as pairs trading, but the hedge ratio is updated every bar by a Kalman filter instead of a fixed window, and the trade signal is the filter's own forecast error.

**Where it makes money.** Pairs whose relationship drifts slowly over time. No arbitrary window length to choose.

**Where it breaks.** If the filter is allowed to adapt too fast (large delta), it explains away the spread and there is nothing left to trade. If too slow, it is just OLS.

```python
import numpy as np, qsp
from qsp import data
y, x = data.cointegrated_pair()
pos = qsp.kalman_pairs(y, x)
p = np.column_stack([y, x])
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> What does the parameter delta control in this Kalman setup?</summary>

The variance of the random walk on alpha and beta, i.e. how fast the hedge ratio is allowed to change. It trades off responsiveness against noise.

</details>

Code: [`qsp/stat_arb.py`](../qsp/stat_arb.py) · function `qsp.kalman_pairs`

---

## 13. ETF vs basket arbitrage

$$
\text{NAV}_t = \sum_i w_i P_{i,t},\quad z_t = \operatorname{zscore}\left(\ln \frac{\text{ETF}_t}{\text{NAV}_t}\right)
$$

**In plain English.** An ETF should trade at the value of what it holds. When it trades rich, sell the ETF and buy the basket. When cheap, do the reverse.

**Where it makes money.** Fast, liquid ETFs with transparent holdings. Authorised participants keep the gap tight, which is what makes it revert.

**Where it breaks.** Stale component prices (foreign markets closed), fees and taxes that make the gap permanent, and the speed race: this edge is mostly competed away at slow frequencies.

```python
import numpy as np, qsp
from qsp import data
comps, _, _ = data.panel(k=5)
w = np.full(5, 0.2)
etf = comps @ w * 1.001   # your ETF prices here
pos = qsp.basket_arb(etf, comps, w)   # (T, 1 + N)
p = np.column_stack([etf, comps])
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why can an ETF on Japanese stocks trade far from NAV during US hours without being an arbitrage?</summary>

Its components are not trading, so the NAV is stale. The ETF price is the market's estimate of where they will open, not a mispricing.

</details>

Code: [`qsp/stat_arb.py`](../qsp/stat_arb.py) · function `qsp.basket_arb`

---

## 14. PCA residual stat arb

$$
r_{i,t} = \sum_{k=1}^{K} \beta_{ik} F_{k,t} + \varepsilon_{i,t},\quad \text{trade } \operatorname{zscore}\left(\sum \varepsilon_{i}\right) \to 0
$$

**In plain English.** Strip out the common moves of a whole universe (market, sectors) with principal components. What is left is each stock's own wiggle. Bet on it reverting.

**Where it makes money.** Large universes of similar stocks where idiosyncratic moves are mostly noise. This is the backbone of classic equity stat arb.

**Where it breaks.** Crowding. In August 2007 many funds ran similar books, deleveraged at the same time and the residuals moved violently against everyone at once.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel(reversal=0.3)
pos = qsp.pca_stat_arb(P, window=60, n_factors=1)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why use principal components rather than just the market index as the factor?</summary>

PCA finds whatever common drivers actually exist in the data (market, sector, style) without you naming them, so the residual is cleaner than with a single index.

</details>

Code: [`qsp/stat_arb.py`](../qsp/stat_arb.py) · function `qsp.pca_stat_arb`

---

## 15. Lead-lag

$$
s_{t} = \operatorname{sign}\left(\frac{L_t}{L_{t-k}} - 1\right) \text{ applied to the follower}
$$

**In plain English.** When one market reliably moves first (futures before spot, large caps before small caps), use its move to position in the slower one.

**Where it makes money.** Real information delays: thin liquidity, time zones, attention. The slower asset catches up.

**Where it breaks.** Speed. Once enough traders exploit a lag it disappears. Many lead-lags in backtests come from stale prices, not real delays.

```python
import numpy as np, qsp
from qsp import data
leader, follower = data.gbm(seed=1), data.gbm(seed=2)   # use real data
pos = qsp.lead_lag(leader, follower, lag=1)
p = follower
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> How can a lead-lag relationship appear in a backtest but not exist in reality?</summary>

Asynchronous or stale data: if the follower's last price is older than the leader's, the backtest sees a 'delay' that you could never trade at those prices.

</details>

Code: [`qsp/stat_arb.py`](../qsp/stat_arb.py) · function `qsp.lead_lag`

---

[← Mean reversion](02-mean-reversion.md) · [Cross-sectional factors →](04-cross-section.md)

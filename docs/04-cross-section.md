# Family 4 · Cross-sectional factors (16–20)

> Rank many assets, buy the top, short the bottom, stay market neutral.

16. [Cross-sectional momentum](#16-cross-sectional-momentum)
17. [Low-volatility anomaly](#17-low-volatility-anomaly)
18. [Betting against beta](#18-betting-against-beta)
19. [Factor long-short (value, quality...)](#19-factor-long-short-value-quality)
20. [Residual momentum](#20-residual-momentum)

---

## 16. Cross-sectional momentum

$$
\text{score}_i = \frac{P_{i,t-21}}{P_{i,t-252}} - 1,\quad \text{long top } 20\%,\ \text{short bottom } 20\%
$$

**In plain English.** Rank all assets by their 12-month return (skipping the last month). Buy the winners, short the losers. Rebalance monthly.

**Where it makes money.** One of the most documented anomalies: it shows up in stocks, countries, currencies and commodities over two centuries of data.

**Where it breaks.** Momentum crashes: when a bear market ends, the beaten-down losers rally hardest and the short leg explodes (2009 is the classic case).

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel(momentum=1.0)
pos = qsp.xs_momentum(P, lookback=252, skip=21)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Momentum crashes tend to happen right after market rebounds. Why?</summary>

After a bear market the loser portfolio is full of high-beta stocks. When the market rebounds, those high-beta shorts rally the most, so the long-short book is effectively short the market at the worst moment.

</details>

Code: [`qsp/cross_section.py`](../qsp/cross_section.py) · function `qsp.xs_momentum`

---

## 17. Low-volatility anomaly

$$
\text{score}_i = -\sigma_{i,63},\quad \text{long calmest},\ \text{short wildest},\ \text{risk-balanced legs}
$$

**In plain English.** Calm stocks have historically earned as much as or more than wild ones, with far less risk. Own the calm, short the wild.

**Where it makes money.** Leverage-constrained investors chase high-volatility stocks for upside, overpricing them. Low-vol stocks are left cheap.

**Where it breaks.** Speculative melt-ups led by high-volatility names, and rising rates which hit bond-like low-vol stocks.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel()
pos = qsp.low_volatility(P, window=63)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why does low volatility outperforming contradict the textbook CAPM?</summary>

CAPM says higher risk earns higher return. The anomaly shows the opposite for volatility and beta, which points to constraints and behaviour rather than rational pricing.

</details>

Code: [`qsp/cross_section.py`](../qsp/cross_section.py) · function `qsp.low_volatility`

---

## 18. Betting against beta

$$
w_L \propto \frac{1}{\beta_L},\ w_H \propto -\frac{1}{\beta_H}\ \Rightarrow\ \beta_{\text{portfolio}} \approx 0
$$

**In plain English.** Buy low-beta assets and lever them up, short high-beta assets and scale them down, so the whole book has zero market exposure and earns the beta mispricing.

**Where it makes money.** Same story as low vol: investors who cannot borrow buy high-beta assets instead, so the security market line is too flat.

**Where it breaks.** Funding stress. The long leg is levered, so when borrowing gets expensive or margins rise the strategy is forced to cut at bad prices.

```python
import numpy as np, qsp
from qsp import data
P, m, _ = data.panel()
pos = qsp.betting_against_beta(P, m, window=252)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why lever the low-beta leg instead of just going long low beta and short high beta?</summary>

Without scaling, the book would have negative market beta and its returns would mostly be a short market bet. Scaling each leg to beta 1 isolates the anomaly.

</details>

Code: [`qsp/cross_section.py`](../qsp/cross_section.py) · function `qsp.betting_against_beta`

---

## 19. Factor long-short (value, quality...)

$$
w_{i,t} = \operatorname{LS}(\text{score}_{i,t}),\quad \text{rebalance every } 21 \text{ bars}
$$

**In plain English.** A generic engine for any ranking you believe in: cheapness (value), profitability (quality), analyst revisions, sentiment. Long the best scores, short the worst.

**Where it makes money.** Whatever your score captures: value pays for distress risk, quality for investor neglect of boring stability.

**Where it breaks.** Factor droughts that last years (value lost from 2017 to 2020), and scores that use information you would not have had at the time.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel()
scores = np.random.default_rng(0).standard_normal(P.shape)  # your value / quality scores
pos = qsp.factor_long_short(scores, rebalance=21)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> What is look-ahead bias in a value factor backtest, concretely?</summary>

Using a company's annual earnings on the fiscal year-end date, when they were only published months later. The backtest trades on numbers nobody had yet.

</details>

Code: [`qsp/cross_section.py`](../qsp/cross_section.py) · function `qsp.factor_long_short`

---

## 20. Residual momentum

$$
\varepsilon_{i,t} = r_{i,t} - \hat\beta_i r_{m,t},\quad \text{score}_i = \frac{\sum \varepsilon_i}{\sigma(\varepsilon_i)}
$$

**In plain English.** Momentum, but only the part a stock earned on its own after removing the market's influence. Rank on that instead of raw return.

**Where it makes money.** Keeps the stock-specific trend (earnings surprises being slowly priced in) and drops the market beta that causes momentum crashes.

**Where it breaks.** Bad beta estimates in short windows, and stocks whose 'residual' is really a missing factor such as a sector move.

```python
import numpy as np, qsp
from qsp import data
P, m, _ = data.panel(momentum=1.0)
pos = qsp.residual_momentum(P, m, window=252, skip=21)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why does residual momentum suffer smaller crashes than plain momentum?</summary>

Plain momentum's losers carry high beta after a sell-off; removing the market component strips that hidden market bet out of the ranking.

</details>

Code: [`qsp/cross_section.py`](../qsp/cross_section.py) · function `qsp.residual_momentum`

---

[← Statistical arbitrage](03-stat-arb.md) · [Risk premia & sizing →](05-risk-premia.md)

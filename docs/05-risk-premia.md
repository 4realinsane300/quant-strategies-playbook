# Family 5 · Risk premia & sizing (21–25)

> Get paid for carrying risk others want to get rid of, in the right size.

21. [Volatility targeting](#21-volatility-targeting)
22. [Risk parity](#22-risk-parity)
23. [Carry](#23-carry)
24. [Variance risk premium](#24-variance-risk-premium)
25. [Term structure (contango / backwardation)](#25-term-structure-contango--backwardation)

---

## 21. Volatility targeting

$$
\text{scale}_t = \min\left(L_{\max},\ \frac{\sigma^*}{\hat\sigma_t}\right),\quad w_t = \text{scale}_t \cdot s_t
$$

**In plain English.** Size every position so the strategy runs at a constant risk level: smaller when the market is wild, bigger when it is calm.

**Where it makes money.** Volatility clusters: calm follows calm, storms follow storms. Cutting size in storms lowers drawdowns and often raises the Sharpe ratio.

**Where it breaks.** Sudden gaps from very calm markets (February 2018): the strategy is at maximum size exactly when volatility jumps.

```python
import numpy as np, qsp
from qsp import data
p = data.gbm(sigma=0.35)
pos = qsp.vol_targeting(np.ones_like(p), p, target_vol=0.10)
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Why does volatility targeting tend to improve the Sharpe ratio of stock indices?</summary>

High-volatility periods have not had proportionally higher returns, so cutting exposure then removes more risk than return.

</details>

Code: [`qsp/risk_premia.py`](../qsp/risk_premia.py) · function `qsp.vol_targeting`

---

## 22. Risk parity

$$
w_i = \frac{1/\sigma_i}{\sum_j 1/\sigma_j}
$$

**In plain English.** Give each asset the same amount of risk, not the same amount of money. Bonds get a bigger weight than stocks because they move less.

**Where it makes money.** Diversification that actually diversifies: a 60/40 portfolio gets about 90% of its risk from stocks; risk parity spreads it out.

**Where it breaks.** When stocks and bonds fall together (2022). The equal-risk assumption relies on them not crashing at the same time.

```python
import numpy as np, qsp
from qsp import data
P, _, _ = data.panel(k=6)
pos = qsp.risk_parity(P, window=63)
p = P
print(qsp.backtest(p, pos, cost_bps=5)['sharpe'])
```

<details>
<summary><b>Interview question:</b> Inverse-volatility weights equal true risk parity only under which condition?</summary>

When all assets have the same pairwise correlation. Otherwise the equal-risk-contribution weights need the full covariance matrix.

</details>

Code: [`qsp/risk_premia.py`](../qsp/risk_premia.py) · function `qsp.risk_parity`

---

## 23. Carry

$$
\text{carry}_i = \frac{F_{i,\text{near}} - F_{i,\text{far}}}{F_{i,\text{far}}}\ \text{(futures)},\quad \text{long high carry},\ \text{short low}
$$

**In plain English.** Own what pays you to hold it (high interest rate currencies, futures in backwardation, positive funding) and short what costs you to hold.

**Where it makes money.** Investors pay to offload risk: hedgers in commodities, savers in low-rate currencies. Carry collects that premium every day the price does not move.

**Where it breaks.** Carry is short crash risk: 'picking up pennies in front of a steamroller'. The yen carry unwind of 2008 wiped out years of gains in weeks.

```python
import numpy as np, qsp
from qsp import data
carry_scores = np.tile([0.01, 0.05, -0.02, 0.03, 0.0], (500, 1))  # roll yields
pos = qsp.carry(carry_scores)
```

<details>
<summary><b>Interview question:</b> Uncovered interest parity says high-rate currencies should depreciate. Why does FX carry still make money on average?</summary>

Empirically high-rate currencies have not fallen enough to offset the rate gap; the excess return is compensation for the crash risk they carry.

</details>

Code: [`qsp/risk_premia.py`](../qsp/risk_premia.py) · function `qsp.carry`

---

## 24. Variance risk premium

$$
\text{VRP}_t = \sigma^{\text{implied}}_t - \sigma^{\text{realised}}_t,\quad \text{sell vol if } \text{VRP}_t > m
$$

**In plain English.** Options usually price in more movement than actually happens. Sell volatility (options, variance swaps) when implied is well above realised.

**Where it makes money.** Investors pay up for insurance against crashes. Selling it earns the premium most of the time.

**Where it breaks.** The day the crash comes. Returns are steady small gains and rare enormous losses (February 2018 short-vol products lost over 90% in a day). Size for the tail.

```python
import numpy as np, qsp
from qsp import data
p = data.gbm(sigma=0.15)
implied = np.full(len(p), 0.20)   # your implied vol series
vol_signal = qsp.variance_risk_premium(implied, p)   # -1 = sell vol
```

<details>
<summary><b>Interview question:</b> Why can a short-volatility strategy have a great Sharpe ratio and still be a terrible strategy?</summary>

Sharpe treats upside and downside symmetrically and ignores skew. Short vol has extreme negative skew, so years of good Sharpe can be erased by one tail event.

</details>

Code: [`qsp/risk_premia.py`](../qsp/risk_premia.py) · function `qsp.variance_risk_premium`

---

## 25. Term structure (contango / backwardation)

$$
\text{slope}_t = \frac{F_{2,t}}{F_{1,t}} - 1,\quad s_t = -\operatorname{sign}(\text{slope}_t)
$$

**In plain English.** When later futures are more expensive than near ones (contango), a long holder bleeds as contracts roll, so short the front. When backwardated, go long.

**Where it makes money.** Volatility futures sit in contango most of the time, and commodity curves reward the side that provides hedging.

**Where it breaks.** Sudden shocks flip the curve into backwardation overnight. Short-vol-in-contango is the same trade that blows up in a crash.

```python
import numpy as np, qsp
from qsp import data
front, second = np.array([20., 20., 20.]), np.array([22., 20., 18.])
print(qsp.term_structure(front, second))   # [-1, 0, 1]
```

<details>
<summary><b>Interview question:</b> What is roll yield and why does it exist even if spot prices do not move?</summary>

Roll yield is the gain or loss from a futures price converging to spot as it nears expiry. In contango futures drift down toward spot, so a long position loses even with flat spot.

</details>

Code: [`qsp/risk_premia.py`](../qsp/risk_premia.py) · function `qsp.term_structure`

---

[← Cross-sectional factors](04-cross-section.md) · [Regime, timing & glue →](06-regime.md)

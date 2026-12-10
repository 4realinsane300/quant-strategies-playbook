"""Generate docs/*.md, data/strategies.json and data/strategies.csv from scripts/catalog.py."""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from catalog import FAMILIES, S  # noqa: E402

FAM = {k: (title, intro) for k, title, intro in FAMILIES}
MOD = {"trend": "trend", "mean-reversion": "mean_reversion", "stat-arb": "stat_arb",
       "cross-section": "cross_section", "risk-premia": "risk_premia", "regime": "regime"}
USAGE = {
 "ts_momentum": "p = data.trending()\npos = qsp.ts_momentum(p, lookback=252, skip=21)",
 "ma_crossover": "p = data.trending()\npos = qsp.ma_crossover(p, fast=50, slow=200)",
 "donchian_breakout": "p = data.trending()\npos = qsp.donchian_breakout(p, entry=55, exit=20)",
 "macd_trend": "p = data.trending()\npos = qsp.macd_trend(p)",
 "dual_momentum": "P, _, _ = data.panel(k=5, momentum=1.0)\npos = qsp.dual_momentum(P, lookback=252)",
 "zscore_reversion": "p = data.mean_reverting()\npos = qsp.zscore_reversion(p, window=20, entry=2, exit=0.5)",
 "bollinger_fade": "p = data.mean_reverting()\npos = qsp.bollinger_fade(p, window=20, k=2)",
 "rsi_reversion": "p = data.mean_reverting()\npos = qsp.rsi_reversion(p, n=14)",
 "short_term_reversal": "P, _, _ = data.panel(reversal=0.3)\npos = qsp.short_term_reversal(P, lookback=5)",
 "ou_reversion": "p = data.mean_reverting()\nprint(qsp.ou_fit(np.log(p)))   # theta, mean, half-life\npos = qsp.ou_reversion(p, window=120)",
 "pairs_trading": "y, x = data.cointegrated_pair()\nprint(qsp.engle_granger_t(y, x))   # below about -3.4 = cointegrated\npos = qsp.pairs_trading(y, x)        # (T, 2)\np = np.column_stack([y, x])",
 "kalman_pairs": "y, x = data.cointegrated_pair()\npos = qsp.kalman_pairs(y, x)\np = np.column_stack([y, x])",
 "basket_arb": "comps, _, _ = data.panel(k=5)\nw = np.full(5, 0.2)\netf = comps @ w * 1.001   # your ETF prices here\npos = qsp.basket_arb(etf, comps, w)   # (T, 1 + N)\np = np.column_stack([etf, comps])",
 "pca_stat_arb": "P, _, _ = data.panel(reversal=0.3)\npos = qsp.pca_stat_arb(P, window=60, n_factors=1)",
 "lead_lag": "leader, follower = data.gbm(seed=1), data.gbm(seed=2)   # use real data\npos = qsp.lead_lag(leader, follower, lag=1)\np = follower",
 "xs_momentum": "P, _, _ = data.panel(momentum=1.0)\npos = qsp.xs_momentum(P, lookback=252, skip=21)",
 "low_volatility": "P, _, _ = data.panel()\npos = qsp.low_volatility(P, window=63)",
 "betting_against_beta": "P, m, _ = data.panel()\npos = qsp.betting_against_beta(P, m, window=252)",
 "factor_long_short": "P, _, _ = data.panel()\nscores = np.random.default_rng(0).standard_normal(P.shape)  # your value / quality scores\npos = qsp.factor_long_short(scores, rebalance=21)",
 "residual_momentum": "P, m, _ = data.panel(momentum=1.0)\npos = qsp.residual_momentum(P, m, window=252, skip=21)",
 "vol_targeting": "p = data.gbm(sigma=0.35)\npos = qsp.vol_targeting(np.ones_like(p), p, target_vol=0.10)",
 "risk_parity": "P, _, _ = data.panel(k=6)\npos = qsp.risk_parity(P, window=63)",
 "carry": "carry_scores = np.tile([0.01, 0.05, -0.02, 0.03, 0.0], (500, 1))  # roll yields\npos = qsp.carry(carry_scores)",
 "variance_risk_premium": "p = data.gbm(sigma=0.15)\nimplied = np.full(len(p), 0.20)   # your implied vol series\nvol_signal = qsp.variance_risk_premium(implied, p)   # -1 = sell vol",
 "term_structure": "front, second = np.array([20., 20., 20.]), np.array([22., 20., 18.])\nprint(qsp.term_structure(front, second))   # [-1, 0, 1]",
 "efficiency_regime": "p = data.trending()\npos = qsp.efficiency_regime(p, n=15, threshold=0.3)",
 "atr_breakout": "o, h, l, c = data.ohlc(data.trending())\npos = qsp.atr_breakout(h, l, c, n=20, k=2)\np = c",
 "turn_of_month": "p = data.gbm(1260)\npos = qsp.turn_of_month(data.month_ids(len(p)))",
 "kelly_sizing": "p = data.trending()\nsig = qsp.ma_crossover(p, 20, 100)\npos = qsp.kelly_sizing(sig, p, window=252, fraction=0.5)",
 "ensemble_vote": "p = data.trending()\npos = qsp.ensemble_vote(qsp.ts_momentum(p), qsp.ma_crossover(p), qsp.macd_trend(p), threshold=0.3)",
}
NO_BT = {"variance_risk_premium", "term_structure", "carry"}


def strategy_md(s):
    n = f"{s['n']:02d}"
    code = USAGE[s["fn"]]
    if s["fn"] not in NO_BT:
        if "\np = " not in code and not code.startswith("p = "):
            code += "\np = P" if "P, " in code or "P =" in code else ""
        code += "\nprint(qsp.backtest(p, pos, cost_bps=5)['sharpe'])"
    return f"""## {n}. {s['name']}

$$
{s['formula']}
$$

**In plain English.** {s['plain']}

**Where it makes money.** {s['edge']}

**Where it breaks.** {s['breaks']}

```python
import numpy as np, qsp
from qsp import data
{code}
```

<details>
<summary><b>Interview question:</b> {s['q']}</summary>

{s['a']}

</details>

Code: [`qsp/{MOD[s['fam']]}.py`](../qsp/{MOD[s['fam']]}.py) · function `qsp.{s['fn']}`

---
"""


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    for i, (key, title, intro) in enumerate(FAMILIES, 1):
        items = [s for s in S if s["fam"] == key]
        rng = f"{items[0]['n']:02d}–{items[-1]['n']:02d}"
        toc = "\n".join(f"{s['n']:02d}. [{s['name']}](#{s['n']:02d}-{s['name'].lower().replace(' ', '-').replace('(', '').replace(')', '').replace(',', '').replace('/', '').replace('.', '')})" for s in items)
        body = "\n".join(strategy_md(s) for s in items)
        prev_l = f"[← {FAMILIES[i-2][1]}](0{i-1}-{FAMILIES[i-2][0]}.md)" if i > 1 else "[← README](../README.md)"
        next_l = f"[{FAMILIES[i][1]} →](0{i+1}-{FAMILIES[i][0]}.md)" if i < len(FAMILIES) else "[README →](../README.md)"
        (docs / f"0{i}-{key}.md").write_text(f"""# Family {i} · {title} ({rng})

> {intro}

{toc}

---

{body}
{prev_l} · {next_l}
""")
    (ROOT / "data").mkdir(exist_ok=True)
    rows = [dict(id=s["n"], family=FAM[s["fam"]][0], name=s["name"], function=f"qsp.{s['fn']}", formula=s["formula"],
                 plain_english=s["plain"], makes_money=s["edge"], breaks=s["breaks"], interview_question=s["q"], answer=s["a"]) for s in S]
    (ROOT / "data" / "strategies.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    with open(ROOT / "data" / "strategies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("docs + data written:", len(rows), "strategies")


if __name__ == "__main__":
    main()

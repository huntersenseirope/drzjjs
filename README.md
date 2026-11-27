> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

# Pairs Trading Research Skill

[![CI](https://github.com/nutdnuy/pairs-trading-research-skill/actions/workflows/test.yml/badge.svg)](https://github.com/nutdnuy/pairs-trading-research-skill/actions/workflows/test.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An auditable research workflow for finding, testing, and reviewing pairs-trading candidates. It combines interpretable statistical methods with explicit out-of-sample validation and cost-aware backtesting.

- Use PCA and DBSCAN to shrink a large search universe.
- Test cointegration, residual stationarity, and mean reversion.
- Control false discoveries when evaluating many pairs.
- Keep formation and out-of-sample periods separate.
- Account for transaction costs, borrow costs, and turnover.
- Generate machine-readable metrics and an audit report.

> This repository is intended for research only. It does not connect to a broker or execute orders.

## Workflow

![Pairs Trading Research Workflow](assets/pairs-trading-workflow.png)

The workflow follows a single continuous path:

1. Load a wide adjusted-price CSV and validate dates, prices, and coverage.
2. Generate candidate pairs directly, or reduce a large universe with PCA and DBSCAN.
3. Test cointegration and build the residual spread with OLS.
4. Measure stationarity, half-life, zero crossings, and rolling stability.
5. Apply Benjamini-Hochberg false discovery rate control and rank the candidates.
6. Freeze a formation/out-of-sample split before evaluating trading results.
7. Backtest a rolling z-score state machine under realistic cost assumptions.
8. Review metrics, trades, warnings, and the final audit status.

## What the System Checks

| Stage | Method |
|---|---|
| Candidate reduction | PCA on return histories and DBSCAN |
| Pair relationship | Engle-Granger cointegration |
| Spread construction | `log(Y) = alpha + beta × log(X) + residual` |
| Stationarity | ADF test on the residual spread |
| Multiple testing | Benjamini-Hochberg q-value |
| Mean-reversion speed | Estimated half-life |
| Regime stability | Cointegration pass rate across contiguous windows |
| Trading signal | Rolling spread z-score |
| Position sizing | Hedge-ratio-neutral or dollar-neutral |
| Costs | Turnover-based transaction cost and short borrow cost |
| Integrity | Formation/OOS split and signal-at-`t` applied to return `t→t+1` |

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/nutdnuy/pairs-trading-research-skill.git
cd pairs-trading-research-skill
```

Cloning gives you a working copy for the command-line workflow. It does not install the skill into Codex, Claude, or any other agent environment.

### 2. Create a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Inspect the commands

```bash
python scripts/pairs_research.py --help
python scripts/pairs_research.py discover --help
python scripts/pairs_research.py backtest --help
```

## Input Data

Provide a wide-format CSV. Each row is one date, and each asset column holds an adjusted closing price:

```csv
Date,NDAQ,ICE,CME
2022-01-03,69.43,136.15,226.80
2022-01-04,68.92,135.70,225.31
2022-01-05,67.88,134.02,221.46
```

Requirements:

- A parseable date column.
- Strictly positive numeric prices.
- Adjusted prices that reflect the data vendor's split and dividend policy.
- Sufficient aligned observations; the default minimum is 120.
- Point-in-time constituents for historical universes whenever possible to
  reduce survivorship bias.

CSV files and the `run/` directory are ignored by Git to reduce the risk of
publishing private data or experiment outputs.

## Usage

### Discover and rank candidate pairs

For a large universe, reduce the candidate set with PCA and DBSCAN before
running pairwise tests:

```bash
python scripts/pairs_research.py discover \
  --prices data/prices.csv \
  --date-col Date \
  --output-dir run/discovery \
  --cluster pca-dbscan \
  --pca-components 20 \
  --dbscan-eps 1.5 \
  --dbscan-min-samples 3 \
  --alpha 0.05 \
  --fdr 0.10 \
  --max-half-life 60 \
  --min-stability 0.67
```

For a small universe with a clear economic rationale, test every eligible pair:

```bash
python scripts/pairs_research.py discover \
  --prices data/sector-etfs.csv \
  --date-col Date \
  --output-dir run/sector-etfs \
  --cluster none \
  --alpha 0.05 \
  --fdr 0.10
```

Outputs:

- `candidate_pairs.csv` contains p-values, q-values, hedge ratios, half-lives,
  zero crossings, stability, correlation, score, and `passed` status.
- `discovery.json` records the configuration, data range, candidate counts,
  and warnings.

Start with high-scoring rows where `passed=True`, then independently review
economic rationale, liquidity, and short availability.

### Backtest a selected pair

```bash
python scripts/pairs_research.py backtest \
  --prices data/prices.csv \
  --date-col Date \
  --y NDAQ \
  --x ICE \
  --formation-ratio 0.60 \
  --lookback 60 \
  --z-window 20 \
  --entry-z 2.0 \
  --exit-z 0.0 \
  --stop-z 4.0 \
  --max-holding 60 \
  --sizing hedge \
  --cost-bps 5 \
  --borrow-bps-annual 100 \
  --output-dir run/ndaq-ice
```

Timing convention:

1. Use information available through time `t` to estimate the rolling
   regression and z-score.
2. Decide the position after observing the signal at `t`.
3. Apply that position to the return from `t` to `t+1`.

This prevents a future return from entering the signal. A production simulation
would still need execution delay, bid-ask spread, and market-impact assumptions
matched to the intended order process.

Outputs:

| File | Contents |
|---|---|
| `daily.csv` | Prices, beta, spread, z-score, weights, turnover, costs, returns, and equity |
| `trades.csv` | Entry, exit, side, holding period, exit reason, and net trade return |
| `metrics.json` | Return, volatility, Sharpe, drawdown, trades, turnover, and costs |
| `audit.json` | Automated checks, overall status, and limitations that require review |

## Example Use Cases

### 1. Search a large equity universe

You have adjusted-close data for 500 stocks and want to avoid testing more than
one hundred thousand pairs.

1. Run `discover --cluster pca-dbscan`.
2. Tune `--dbscan-eps` to avoid excessively large clusters.
3. Bound the test count with `--max-tests`.
4. Keep pairs that pass the q-value, half-life, and stability gates.
5. Confirm a plausible economic relationship before backtesting.

### 2. Validate a predefined thesis

You believe NDAQ and ICE share sufficiently similar business exposure to merit
testing.

1. Create a CSV containing `Date,NDAQ,ICE`.
2. Run `discover --cluster none` to inspect diagnostics.
3. Run `backtest --y NDAQ --x ICE`.
4. Read `audit.json` before interpreting Sharpe or total return.
5. Treat an out-of-sample failure as evidence that the relationship may have
   changed regime, even if formation diagnostics passed.

### 3. Compare sizing methods

Run the same pair twice and change only `--sizing`:

```bash
python scripts/pairs_research.py backtest \
  --prices data/prices.csv --y NDAQ --x ICE \
  --sizing hedge --output-dir run/ndaq-ice-hedge

python scripts/pairs_research.py backtest \
  --prices data/prices.csv --y NDAQ --x ICE \
  --sizing dollar --output-dir run/ndaq-ice-dollar
```

Compare beta exposure, turnover, drawdown, and net return. Do not select the
method solely because it performs best on the final holdout period.

### 4. Stress transaction costs

Run one frozen configuration with several cost assumptions, such as 2, 5, 10,
and 20 basis points. Check whether the strategy retains an edge after costs.
Avoid retuning the entry threshold for each cost scenario because that creates
an additional parameter search.

## Interpreting `audit.json`

- `pass` means the automated gate met its configured threshold.
- `warn` means the result remains interpretable, but its limitation must be
  disclosed.
- `fail` means the run should not be described as validated.

An `overall=pass` result does not automatically establish:

- The pair's economic rationale.
- Borrow availability or locate reliability.
- Liquidity and market impact.
- Adjusted-price and corporate-action quality.
- Point-in-time universe coverage or delisted-security inclusion.
- The absence of selection bias from testing multiple pairs or parameter sets.

## Use as an Agent Skill

[`SKILL.md`](SKILL.md) defines the workflow and decision rules for an AI agent.
Deterministic calculations remain in `scripts/pairs_research.py`.

Example prompt for an agent with access to this repository:

```text
Use the pairs-trading-research workflow to validate my adjusted-price CSV,
discover candidates, backtest the five highest-ranked pairs with a 60/40
formation/OOS split, and summarize every failed audit check.
```

## Repository Structure

```text
pairs-trading-research-skill/
├── assets/
│   └── pairs-trading-workflow.png
├── agents/
│   └── openai.yaml
├── references/
│   ├── data-and-outputs.md
│   └── methodology.md
├── scripts/
│   ├── pairs_research.py
│   └── test_pairs_research.py
├── SKILL.md
├── requirements.txt
└── LICENSE
```

## Methodology and Limitations

- [Methodology and validation gates](references/methodology.md)
- [Input and output contract](references/data-and-outputs.md)

The workflow starts with an interpretable statistical baseline before adding
machine learning. If a classifier is introduced, use it as a meta-labeler and
evaluate it with walk-forward or purged time-series validation rather than
classification accuracy alone.

## Development

Run the test suite:

```bash
python scripts/test_pairs_research.py -v
python -m py_compile scripts/pairs_research.py scripts/test_pairs_research.py
```

CI runs on Python 3.10, 3.11, and 3.12.

## License

[MIT License](LICENSE)


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)

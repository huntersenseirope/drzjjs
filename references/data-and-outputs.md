# Data and outputs

## Contents

1. Input schema
2. Discovery artifacts
3. Backtest artifacts
4. Audit interpretation

## 1. Input schema

Supply a UTF-8 wide CSV:

```csv
Date,AAA,BBB,CCC
2022-01-03,100.1,52.4,81.0
2022-01-04,100.8,52.9,80.7
```

Requirements:

- one parseable date column
- unique ascending dates after normalization
- numeric adjusted-close prices
- strictly positive prices
- at least the command's minimum aligned observations

Adjusted prices reduce split and dividend discontinuities, but the user must
verify the vendor's adjustment policy. Point-in-time membership, delisted
assets, borrow history, and volume are not inferable from this schema.

## 2. Discovery artifacts

- `candidate_pairs.csv`: all tested pairs with p/q-values, hedge ratio,
  half-life, zero crossings, stability, correlation, cluster, score, and pass
  status.
- `discovery.json`: configuration, data range, counts, exclusions, and warnings.

Sort candidates by `passed` then `score`. A passed row is a research candidate,
not an instruction to trade.

## 3. Backtest artifacts

- `daily.csv`: prices, beta, spread, z-score, positions, weights, gross/net
  return, costs, and equity.
- `trades.csv`: completed and open trade episodes with entry/exit timestamps,
  side, holding period, exit reason, and net return.
- `metrics.json`: sample, formation diagnostics, return, risk, trade, exposure,
  and cost metrics.
- `audit.json`: pass/warn/fail checks and limitations.

## 4. Audit interpretation

- **pass:** the automated check met its configured threshold.
- **warn:** interpretation is still possible, but disclose the limitation.
- **fail:** do not present the run as validated.

Automated audit cannot verify economic rationale, short availability, the
quality of corporate-action adjustments, or whether the universe was truly
point-in-time. Document these separately.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)

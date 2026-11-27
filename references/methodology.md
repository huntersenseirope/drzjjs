# Methodology

## Contents

1. Research contract
2. Candidate discovery
3. Diagnostics
4. Backtest timing
5. Costs and sizing
6. Validation gates
7. Optional machine learning

## 1. Research contract

Separate the workflow into:

- **Formation:** choose the universe, clusters, pair, model family, and initial
  parameters.
- **Validation:** tune only with rolling or purged time-aware folds.
- **Holdout:** evaluate once after choices are frozen.

Record every pair and parameter tried. Searching until one backtest looks good
creates selection bias even if each individual backtest is correctly timed.

## 2. Candidate discovery

For a wide adjusted-price matrix:

1. Sort dates and remove duplicate timestamps.
2. Require positive finite prices and sufficient aligned observations.
3. Compute log returns.
4. For large universes, fit PCA to instrument return histories and cluster the
   instrument loadings with DBSCAN. Standardize features using formation data
   only.
5. Test candidate pairs inside each cluster with Engle-Granger cointegration.
6. Fit `log(Y) = alpha + beta * log(X) + residual`.
7. Apply ADF to the residual and Benjamini-Hochberg correction across all tested
   pairs.

PCA/DBSCAN is a search-space reducer, not proof of a trading relationship.

## 3. Diagnostics

Compute at least:

- Engle-Granger p-value and FDR-adjusted q-value
- residual ADF p-value
- hedge ratio and intercept
- half-life from `delta(spread_t) = lambda * spread_(t-1) + error`
- residual zero crossings
- log-return correlation
- rolling-window pass rate
- aligned observation count

Half-life is `-log(2) / lambda` when `lambda < 0`. Non-negative lambda means the
estimated spread is not mean reverting. Require enough zero crossings to avoid
selecting a slowly drifting residual that happens to pass one test.

Use rolling subwindows to expose regime instability. A useful candidate should
pass in more than one contiguous window, not merely over the full sample.

## 4. Backtest timing

At close `t`:

1. Fit the rolling regression using observations no later than `t`.
2. Compute the current spread and z-score.
3. Update the state machine.
4. Apply the new weights to returns from `t` to `t+1`.

This is a close-to-close research convention. A production simulation must add
an execution delay or auction model consistent with the intended order type.

Enter long spread when `z <= -entry_z`; enter short spread when
`z >= entry_z`. Exit when the spread reaches the configured mean threshold.
Stop out if divergence reaches `stop_z` or the maximum holding period.

## 5. Costs and sizing

For hedge-ratio-neutral sizing, normalize `(1, -beta)` by gross exposure. For
dollar-neutral sizing, use `(0.5, -0.5)`. These are not interchangeable.

Charge:

- turnover times one-way transaction cost
- annualized borrow cost on short notional

Also disclose unmodeled spread, market impact, borrow availability, dividends,
corporate actions, delistings, and venue constraints.

## 6. Validation gates

Do not promote a result unless:

- input checks pass
- formation cointegration and residual ADF pass
- q-value is acceptable after multiple testing
- half-life is positive and shorter than the allowed horizon
- rolling stability is adequate
- there are enough out-of-sample observations and trades
- costs are non-zero or omission is explicit
- maximum drawdown and turnover are reported
- no final-holdout tuning occurred
- economic rationale and implementation feasibility are documented

For many strategies or parameter searches, supplement ordinary Sharpe with a
probabilistic or deflated Sharpe measure and retain the full trial ledger.

## 7. Optional machine learning

Use ML as a meta-labeler that decides whether to accept a baseline signal.
Start with logistic regression. Potential features include:

- z-score magnitude and change
- half-life and rolling ADF statistic
- spread volatility
- pair correlation and correlation change
- beta drift
- volume, borrow, and liquidity measures
- market and sector regime

Fit transformations inside each training fold. Use walk-forward, purged K-fold,
or combinatorial purged validation when event labels overlap. Compare economic
metrics after costs, not classifier accuracy alone.

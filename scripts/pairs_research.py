#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Deterministic pairs-trading discovery and backtest research CLI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller, coint


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_finite(payload), indent=2, sort_keys=True) + "\n")


def public_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: value
        for key, value in vars(args).items()
        if key != "func" and not callable(value)
    }


def load_prices(path: str, date_col: str, min_obs: int) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(path)
    if date_col not in raw.columns:
        raise ValueError(f"missing date column: {date_col}")
    dates = pd.to_datetime(raw[date_col], errors="coerce", utc=True, format="mixed")
    if dates.isna().any():
        raise ValueError(f"{int(dates.isna().sum())} unparseable dates")
    prices = raw.drop(columns=[date_col]).apply(pd.to_numeric, errors="coerce")
    prices.index = dates.dt.tz_convert(None)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    warnings: list[str] = []
    keep: list[str] = []
    for col in prices:
        series = prices[col]
        if (series.dropna() <= 0).any():
            warnings.append(f"{col}: excluded because prices are non-positive")
        elif series.notna().sum() < min_obs:
            warnings.append(f"{col}: excluded because observations < {min_obs}")
        else:
            keep.append(col)
    prices = prices[keep].ffill(limit=3)
    if len(keep) < 2:
        raise ValueError("fewer than two valid instruments")
    return prices, warnings


def ols_spread(y: pd.Series, x: pd.Series) -> tuple[float, float, pd.Series]:
    aligned = pd.concat([y, x], axis=1).dropna()
    ly, lx = np.log(aligned.iloc[:, 0]), np.log(aligned.iloc[:, 1])
    fit = sm.OLS(ly, sm.add_constant(lx)).fit()
    alpha, beta = float(fit.params.iloc[0]), float(fit.params.iloc[1])
    return alpha, beta, ly - alpha - beta * lx


def half_life(spread: pd.Series) -> float:
    s = spread.dropna()
    lagged = s.shift(1)
    delta = s.diff()
    reg = pd.concat([delta, lagged], axis=1).dropna()
    if len(reg) < 20:
        return math.nan
    lam = float(sm.OLS(reg.iloc[:, 0], sm.add_constant(reg.iloc[:, 1])).fit().params.iloc[1])
    return -math.log(2) / lam if lam < 0 else math.inf


def zero_crossings(spread: pd.Series) -> int:
    centered = spread - spread.mean()
    signs = np.sign(centered.to_numpy())
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0


def rolling_pass_rate(y: pd.Series, x: pd.Series, alpha: float, windows: int) -> float:
    aligned = pd.concat([y, x], axis=1).dropna()
    if windows <= 1:
        return float(coint(np.log(aligned.iloc[:, 0]), np.log(aligned.iloc[:, 1]))[1] < alpha)
    size = len(aligned) // windows
    passed = 0
    tested = 0
    for idx in range(windows):
        start = idx * size
        end = len(aligned) if idx == windows - 1 else (idx + 1) * size
        chunk = aligned.iloc[start:end]
        if len(chunk) < 40:
            continue
        tested += 1
        passed += int(coint(np.log(chunk.iloc[:, 0]), np.log(chunk.iloc[:, 1]))[1] < alpha)
    return passed / tested if tested else 0.0


def diagnose_pair(
    y: pd.Series, x: pd.Series, alpha: float, stability_windows: int
) -> dict[str, Any]:
    aligned = pd.concat([y, x], axis=1).dropna()
    ly, lx = np.log(aligned.iloc[:, 0]), np.log(aligned.iloc[:, 1])
    coint_stat, coint_p, _ = coint(ly, lx)
    intercept, beta, spread = ols_spread(aligned.iloc[:, 0], aligned.iloc[:, 1])
    adf_stat, adf_p, *_ = adfuller(spread, autolag="AIC")
    returns = np.log(aligned).diff().dropna()
    return {
        "observations": len(aligned),
        "intercept": intercept,
        "beta": beta,
        "coint_stat": float(coint_stat),
        "coint_p": float(coint_p),
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "half_life": half_life(spread),
        "zero_crossings": zero_crossings(spread),
        "return_correlation": float(returns.corr().iloc[0, 1]),
        "stability_pass_rate": rolling_pass_rate(
            aligned.iloc[:, 0], aligned.iloc[:, 1], alpha, stability_windows
        ),
    }


def bh_qvalues(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * len(p) / np.arange(1, len(p) + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)
    q = np.empty_like(q_ranked)
    q[order] = q_ranked
    return q.tolist()


def cluster_memberships(
    prices: pd.DataFrame, mode: str, n_components: int, eps: float, min_samples: int
) -> dict[str, int]:
    if mode == "none" or (mode == "auto" and prices.shape[1] <= 30):
        return {col: 0 for col in prices}
    returns = np.log(prices).diff().dropna(axis=0, how="all")
    usable = returns.dropna(axis=1)
    if usable.shape[1] < 2:
        raise ValueError("not enough fully aligned instruments for clustering")
    count = max(1, min(n_components, usable.shape[0], usable.shape[1]))
    loadings = PCA(n_components=count, random_state=0).fit(usable).components_.T
    features = StandardScaler().fit_transform(loadings)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features)
    memberships = {col: -1 for col in prices}
    memberships.update(dict(zip(usable.columns, labels.astype(int))))
    return memberships


def discovery(args: argparse.Namespace) -> int:
    prices, warnings = load_prices(args.prices, args.date_col, args.min_obs)
    memberships = cluster_memberships(
        prices, args.cluster, args.pca_components, args.dbscan_eps, args.dbscan_min_samples
    )
    pairs: list[tuple[str, str, int]] = []
    for cluster in sorted(set(memberships.values())):
        if cluster < 0:
            continue
        names = [name for name, label in memberships.items() if label == cluster]
        pairs.extend((y, x, cluster) for y, x in combinations(names, 2))
    if len(pairs) > args.max_tests:
        raise ValueError(
            f"{len(pairs)} candidate tests exceed --max-tests={args.max_tests}; "
            "use clustering or narrow the universe"
        )
    rows: list[dict[str, Any]] = []
    for y_name, x_name, cluster in pairs:
        try:
            stats = diagnose_pair(
                prices[y_name], prices[x_name], args.alpha, args.stability_windows
            )
            rows.append({"y": y_name, "x": x_name, "cluster": cluster, **stats})
        except Exception as exc:
            warnings.append(f"{y_name}/{x_name}: diagnostic failed: {exc}")
    if not rows:
        raise ValueError("no pairs could be diagnosed")
    qvalues = bh_qvalues([row["coint_p"] for row in rows])
    for row, qvalue in zip(rows, qvalues):
        row["coint_q"] = qvalue
        row["passed"] = bool(
            qvalue <= args.fdr
            and row["adf_p"] <= args.alpha
            and 0 < row["half_life"] <= args.max_half_life
            and row["zero_crossings"] >= args.min_crossings
            and row["stability_pass_rate"] >= args.min_stability
        )
        half_life_penalty = min(float(row["half_life"]), args.max_half_life * 2)
        row["score"] = (
            -math.log10(max(qvalue, 1e-12))
            + row["stability_pass_rate"]
            + math.log1p(row["zero_crossings"])
            - half_life_penalty / args.max_half_life
        )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(["passed", "score"], ascending=[False, False])
    frame.to_csv(out / "candidate_pairs.csv", index=False)
    write_json(
        out / "discovery.json",
        {
            "command": "discover",
            "input": str(Path(args.prices).resolve()),
            "date_start": prices.index.min().isoformat(),
            "date_end": prices.index.max().isoformat(),
            "instruments": prices.shape[1],
            "candidate_tests": len(rows),
            "passed": int(frame["passed"].sum()),
            "cluster_mode": args.cluster,
            "config": public_config(args),
            "warnings": warnings
            + [
                "Economic rationale, point-in-time membership, liquidity, and borrow "
                "availability require external verification."
            ],
        },
    )
    print(f"wrote {len(frame)} tested pairs; {int(frame['passed'].sum())} passed: {out}")
    return 0


@dataclass
class PositionState:
    side: int = 0
    entry_date: str | None = None
    entry_equity: float = 1.0
    holding: int = 0
    entry_z: float | None = None


def annualized_metrics(returns: pd.Series, equity: pd.Series, periods: int) -> dict[str, float]:
    clean = returns.fillna(0.0)
    years = max(len(clean) / periods, 1 / periods)
    total = float(equity.iloc[-1] - 1)
    annual_return = float(equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0
    annual_vol = float(clean.std(ddof=1) * math.sqrt(periods))
    sharpe = annual_return / annual_vol if annual_vol > 0 else math.nan
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": total,
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe_zero_rate": sharpe,
        "max_drawdown": float(drawdown.min()),
    }


def make_audit(metrics: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    checks: list[dict[str, str]] = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    formation = metrics["formation_diagnostics"]
    add(
        "formation_cointegration",
        "pass" if formation["coint_p"] <= args.alpha else "fail",
        f"p={formation['coint_p']:.6g}, threshold={args.alpha}",
    )
    add(
        "formation_residual_adf",
        "pass" if formation["adf_p"] <= args.alpha else "fail",
        f"p={formation['adf_p']:.6g}, threshold={args.alpha}",
    )
    add(
        "positive_half_life",
        "pass"
        if 0 < formation["half_life"] <= args.max_half_life
        else "fail",
        f"half_life={formation['half_life']}",
    )
    add(
        "formation_stability",
        "pass"
        if formation["stability_pass_rate"] >= args.min_stability
        else "fail",
        (
            f"rolling_pass_rate={formation['stability_pass_rate']:.3f}, "
            f"threshold={args.min_stability:.3f}"
        ),
    )
    add(
        "out_of_sample_size",
        "pass" if metrics["out_of_sample_observations"] >= args.min_oos_obs else "fail",
        f"observations={metrics['out_of_sample_observations']}",
    )
    add(
        "trade_count",
        "pass" if metrics["closed_trades"] >= args.min_trades else "warn",
        f"closed_trades={metrics['closed_trades']}",
    )
    add(
        "cost_model",
        "pass" if args.cost_bps > 0 else "warn",
        f"transaction_cost_bps={args.cost_bps}",
    )
    add(
        "rolling_parameter_timing",
        "pass",
        "signals use data through t and positions apply to t-to-t+1 returns",
    )
    limitations = [
        "No market impact, bid-ask spread dynamics, order delay, or locate failures.",
        "Adjusted-price, corporate-action, delisting, and point-in-time-universe quality "
        "must be verified externally.",
        "This run does not correct for searching across multiple backtests or parameter sets.",
        "Economic rationale and live borrow/liquidity feasibility are not automated.",
    ]
    statuses = [item["status"] for item in checks]
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {"overall": overall, "checks": checks, "limitations": limitations}


def backtest(args: argparse.Namespace) -> int:
    prices, warnings = load_prices(args.prices, args.date_col, args.min_obs)
    if args.y not in prices or args.x not in prices:
        raise ValueError("requested pair columns are missing")
    pair = prices[[args.y, args.x]].dropna()
    split = int(len(pair) * args.formation_ratio)
    if split < args.lookback or len(pair) - split < args.min_oos_obs:
        raise ValueError("formation or out-of-sample period is too short")
    formation = pair.iloc[:split]
    formation_diag = diagnose_pair(
        formation.iloc[:, 0], formation.iloc[:, 1], args.alpha, args.stability_windows
    )
    log_prices = np.log(pair)
    asset_returns = log_prices.diff().fillna(0.0)
    records: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    state = PositionState()
    equity = 1.0
    prev_wy = prev_wx = 0.0
    for t in range(split, len(pair) - 1):
        window = log_prices.iloc[t - args.lookback + 1 : t + 1]
        fit = sm.OLS(window.iloc[:, 0], sm.add_constant(window.iloc[:, 1])).fit()
        alpha, beta = float(fit.params.iloc[0]), float(fit.params.iloc[1])
        spread_window = window.iloc[:, 0] - alpha - beta * window.iloc[:, 1]
        z_slice = spread_window.iloc[-args.z_window :]
        sigma = float(z_slice.std(ddof=1))
        z = float((z_slice.iloc[-1] - z_slice.mean()) / sigma) if sigma > 0 else 0.0
        old_side = state.side
        exit_reason: str | None = None
        if state.side == 0:
            if z <= -args.entry_z:
                state = PositionState(1, pair.index[t].isoformat(), equity, 0, z)
            elif z >= args.entry_z:
                state = PositionState(-1, pair.index[t].isoformat(), equity, 0, z)
        else:
            state.holding += 1
            mean_exit = (state.side == 1 and z >= args.exit_z) or (
                state.side == -1 and z <= -args.exit_z
            )
            stop_exit = (state.side == 1 and z <= -args.stop_z) or (
                state.side == -1 and z >= args.stop_z
            )
            if mean_exit:
                exit_reason = "mean"
            elif stop_exit:
                exit_reason = "stop"
            elif state.holding >= args.max_holding:
                exit_reason = "time"
            if exit_reason:
                trades.append(
                    {
                        "entry_date": state.entry_date,
                        "exit_date": pair.index[t].isoformat(),
                        "side": "long_spread" if state.side == 1 else "short_spread",
                        "entry_z": state.entry_z,
                        "exit_z": z,
                        "holding_bars": state.holding,
                        "exit_reason": exit_reason,
                        "net_return": equity / state.entry_equity - 1,
                    }
                )
                state = PositionState()
        if args.sizing == "dollar":
            wy, wx = (0.5 * state.side, -0.5 * state.side)
        else:
            gross = 1 + abs(beta)
            wy, wx = (state.side / gross, -state.side * beta / gross)
        turnover = abs(wy - prev_wy) + abs(wx - prev_wx)
        transaction_cost = turnover * args.cost_bps / 10000
        borrow_cost = (max(-wy, 0) + max(-wx, 0)) * args.borrow_bps_annual / 10000 / args.periods
        next_returns = asset_returns.iloc[t + 1]
        gross_return = float(wy * next_returns.iloc[0] + wx * next_returns.iloc[1])
        net_return = gross_return - transaction_cost - borrow_cost
        equity *= math.exp(net_return)
        records.append(
            {
                "signal_date": pair.index[t],
                "return_date": pair.index[t + 1],
                "y_price": pair.iloc[t, 0],
                "x_price": pair.iloc[t, 1],
                "alpha": alpha,
                "beta": beta,
                "spread": spread_window.iloc[-1],
                "zscore": z,
                "old_side": old_side,
                "side": state.side,
                "y_weight": wy,
                "x_weight": wx,
                "turnover": turnover,
                "gross_return": gross_return,
                "transaction_cost": transaction_cost,
                "borrow_cost": borrow_cost,
                "net_return": net_return,
                "equity": equity,
                "exit_reason": exit_reason,
            }
        )
        prev_wy, prev_wx = wy, wx
    daily = pd.DataFrame(records)
    metrics = {
        "pair": {"y": args.y, "x": args.x},
        "date_start": pair.index.min().isoformat(),
        "formation_end": pair.index[split - 1].isoformat(),
        "out_of_sample_start": pair.index[split].isoformat(),
        "date_end": pair.index.max().isoformat(),
        "formation_observations": split,
        "out_of_sample_observations": len(daily),
        "formation_diagnostics": formation_diag,
        **annualized_metrics(daily["net_return"], daily["equity"], args.periods),
        "closed_trades": len(trades),
        "win_rate": float(np.mean([t["net_return"] > 0 for t in trades])) if trades else math.nan,
        "average_trade_return": float(np.mean([t["net_return"] for t in trades]))
        if trades
        else math.nan,
        "turnover": float(daily["turnover"].sum()),
        "transaction_cost_total": float(daily["transaction_cost"].sum()),
        "borrow_cost_total": float(daily["borrow_cost"].sum()),
        "config": public_config(args),
        "warnings": warnings,
    }
    audit = make_audit(metrics, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / "daily.csv", index=False)
    pd.DataFrame(trades).to_csv(out / "trades.csv", index=False)
    write_json(out / "metrics.json", metrics)
    write_json(out / "audit.json", audit)
    print(
        f"wrote backtest with {len(trades)} closed trades; "
        f"audit={audit['overall']}: {out}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prices", required=True, help="Wide adjusted-price CSV")
    common.add_argument("--date-col", default="Date")
    common.add_argument("--min-obs", type=int, default=120)
    common.add_argument("--alpha", type=float, default=0.05)
    common.add_argument("--stability-windows", type=int, default=3)
    common.add_argument("--output-dir", required=True)

    discover = sub.add_parser("discover", parents=[common])
    discover.add_argument("--cluster", choices=["auto", "pca-dbscan", "none"], default="auto")
    discover.add_argument("--pca-components", type=int, default=15)
    discover.add_argument("--dbscan-eps", type=float, default=2.0)
    discover.add_argument("--dbscan-min-samples", type=int, default=2)
    discover.add_argument("--max-tests", type=int, default=10000)
    discover.add_argument("--fdr", type=float, default=0.10)
    discover.add_argument("--max-half-life", type=float, default=60)
    discover.add_argument("--min-crossings", type=int, default=6)
    discover.add_argument("--min-stability", type=float, default=2 / 3)
    discover.set_defaults(func=discovery)

    back = sub.add_parser("backtest", parents=[common])
    back.add_argument("--y", required=True)
    back.add_argument("--x", required=True)
    back.add_argument("--formation-ratio", type=float, default=0.60)
    back.add_argument("--lookback", type=int, default=60)
    back.add_argument("--z-window", type=int, default=20)
    back.add_argument("--entry-z", type=float, default=2.0)
    back.add_argument("--exit-z", type=float, default=0.0)
    back.add_argument("--stop-z", type=float, default=4.0)
    back.add_argument("--max-holding", type=int, default=60)
    back.add_argument("--sizing", choices=["hedge", "dollar"], default="hedge")
    back.add_argument("--cost-bps", type=float, default=5.0)
    back.add_argument("--borrow-bps-annual", type=float, default=100.0)
    back.add_argument("--periods", type=int, default=252)
    back.add_argument("--max-half-life", type=float, default=60)
    back.add_argument("--min-stability", type=float, default=2 / 3)
    back.add_argument("--min-oos-obs", type=int, default=80)
    back.add_argument("--min-trades", type=int, default=5)
    back.set_defaults(func=backtest)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1")
    if args.command == "discover" and not 0 < args.fdr < 1:
        raise ValueError("--fdr must be between 0 and 1")
    if args.command == "backtest":
        if not 0.2 <= args.formation_ratio <= 0.9:
            raise ValueError("--formation-ratio must be between 0.2 and 0.9")
        if args.z_window > args.lookback:
            raise ValueError("--z-window cannot exceed --lookback")
        if not 0 <= args.exit_z < args.entry_z < args.stop_z:
            raise ValueError("require 0 <= exit-z < entry-z < stop-z")
        if args.cost_bps < 0 or args.borrow_bps_annual < 0:
            raise ValueError("costs cannot be negative")
        if not 0 <= args.min_stability <= 1:
            raise ValueError("--min-stability must be between 0 and 1")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
        return args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

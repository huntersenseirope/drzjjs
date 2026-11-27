#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Smoke tests for the bundled pairs research CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).with_name("pairs_research.py")


class PairsResearchSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(7)
        n = 520
        common = np.cumsum(rng.normal(0.0003, 0.01, n))
        residual = np.zeros(n)
        for idx in range(1, n):
            residual[idx] = 0.82 * residual[idx - 1] + rng.normal(0, 0.012)
        log_a = 4.5 + common + residual
        log_b = 4.0 + common
        log_c = 4.2 + np.cumsum(rng.normal(0.0002, 0.013, n))
        frame = pd.DataFrame(
            {
                "Date": pd.bdate_range("2020-01-01", periods=n),
                "AAA": np.exp(log_a),
                "BBB": np.exp(log_b),
                "CCC": np.exp(log_c),
            }
        )
        self.csv = self.root / "prices.csv"
        frame.to_csv(self.csv, index=False)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_discovery_finds_cointegrated_pair(self) -> None:
        out = self.root / "discover"
        result = self.run_cli(
            "discover",
            "--prices",
            str(self.csv),
            "--output-dir",
            str(out),
            "--cluster",
            "none",
            "--min-stability",
            "0.3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        pairs = pd.read_csv(out / "candidate_pairs.csv")
        row = pairs[(pairs.y == "AAA") & (pairs.x == "BBB")].iloc[0]
        self.assertLess(row.coint_p, 0.05)
        self.assertTrue(bool(row.passed))

    def test_backtest_writes_auditable_artifacts(self) -> None:
        out = self.root / "backtest"
        result = self.run_cli(
            "backtest",
            "--prices",
            str(self.csv),
            "--y",
            "AAA",
            "--x",
            "BBB",
            "--output-dir",
            str(out),
            "--entry-z",
            "1.5",
            "--min-stability",
            "0.3",
            "--min-trades",
            "1",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("daily.csv", "trades.csv", "metrics.json", "audit.json"):
            self.assertTrue((out / name).exists(), name)
        audit = json.loads((out / "audit.json").read_text())
        self.assertIn(audit["overall"], {"pass", "warn"})
        daily = pd.read_csv(out / "daily.csv")
        self.assertTrue(np.isfinite(daily["equity"]).all())
        self.assertTrue((daily["equity"] > 0).all())

    def test_rejects_invalid_threshold_order(self) -> None:
        result = self.run_cli(
            "backtest",
            "--prices",
            str(self.csv),
            "--y",
            "AAA",
            "--x",
            "BBB",
            "--output-dir",
            str(self.root / "bad"),
            "--entry-z",
            "4",
            "--stop-z",
            "2",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("exit-z < entry-z < stop-z", result.stderr)


if __name__ == "__main__":
    unittest.main()

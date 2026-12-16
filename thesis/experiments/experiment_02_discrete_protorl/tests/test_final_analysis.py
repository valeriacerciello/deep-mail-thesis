"""Regression tests for the final held-out analysis infrastructure.

Use synthetic data with known properties instead of relying
on the actual experimental results.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from thesis.experiments.experiment_02_discrete_protorl import (
    analyze_final_gridworld as analysis,
)

from thesis.experiments.experiment_02_discrete_protorl import (
    export_final_gridworld_tables as tables,
)


def make_synthetic_results():
    """Create a complete synthetic experimental dataset."""

    rows = []

    offsets = {
        "dqn": 2.0,
        "uniform": 3.0,
        "protorl": 1.0,
        "protorl_low_alpha": 0.5,
    }

    for i, seed in enumerate(analysis.SEEDS):

        for method in analysis.METHODS:

            for budget in analysis.BUDGETS:

                exploitability = i + offsets[method]

                row = {
                    "seed": seed,
                    "method": method,
                    "budget_per_expert": budget,
                    "exploitability_max": exploitability,
                    "nash_gap": 1.5 * exploitability,
                    "deviation_gain_mu": exploitability,
                    "deviation_gain_nu": 0.5 * exploitability,
                    "unique_states_p1": 20 + i,
                    "unique_states_p2": 10 + i,
                    "bc_ce_p1": 0.01,
                    "bc_ce_p2": 0.02,
                    "accuracy_p1": 0.99,
                    "accuracy_p2": 1.0,
                }

                for expert in (1, 2):

                    if method == "dqn":
                        entropy = np.nan
                        alpha = np.nan

                    elif method == "uniform":
                        entropy = np.log(4)
                        alpha = np.nan

                    elif method == "protorl":
                        entropy = 1.38
                        alpha = 0.095

                    else:
                        entropy = 1.20
                        alpha = 0.0095

                    row[
                        f"full_collection_exploration_seconds_p{expert}"
                    ] = 10.0 + i

                    row[
                        f"full_collection_recent_actor_entropy_p{expert}"
                    ] = entropy

                    row[
                        f"full_collection_final_alpha_p{expert}"
                    ] = alpha

                rows.append(row)

    return pd.DataFrame(rows)


class TestFinalAnalysis(unittest.TestCase):

    def setUp(self):
        self.results = make_synthetic_results()

    def test_descriptive_statistics(self):

        summary = analysis.compute_descriptive_statistics(
            self.results
        )

        stats = summary.loc[
            (100, "protorl"),
            "exploitability_max",
        ]

        # ProtoRL observations are 1, 2, ..., 10.
        self.assertAlmostEqual(stats["mean"], 5.5)
        self.assertAlmostEqual(stats["median"], 5.5)

        self.assertAlmostEqual(
            stats["std"],
            np.sqrt(55 / 6),
        )

        self.assertEqual(len(summary), 12)

    def test_missing_observation_rejected(self):

        incomplete = self.results.iloc[1:].copy()

        with self.assertRaises(ValueError):

            analysis.compute_descriptive_statistics(
                incomplete
            )

    def test_bootstrap_reproducibility(self):

        first = analysis.generate_bootstrap_indices()
        second = analysis.generate_bootstrap_indices()

        np.testing.assert_array_equal(first, second)

        self.assertEqual(first.shape, (10000, 10))

        self.assertTrue((first >= 0).all())
        self.assertTrue((first < 10).all())

    def test_constant_bootstrap_difference(self):

        differences = np.full(10, -2.0)

        indices = analysis.generate_bootstrap_indices()

        lower, upper = analysis.paired_bootstrap_interval(
            differences,
            indices,
        )

        self.assertAlmostEqual(lower, -2.0)
        self.assertAlmostEqual(upper, -2.0)

    def test_bootstrap_percentiles(self):

        differences = np.arange(10, dtype=float)

        # Construct bootstrap samples with known means.
        # Half contain only index 0.
        # Half contain only index 9.
        indices = np.zeros(
            (10000, 10),
            dtype=int,
        )

        indices[5000:] = 9

        lower, upper = analysis.paired_bootstrap_interval(
            differences,
            indices,
        )

        self.assertAlmostEqual(lower, 0.0)
        self.assertAlmostEqual(upper, 9.0)

    def test_paired_comparisons(self):

        # Shuffle rows to verify that pairing depends
        # on seed identity, not the original row order.
        shuffled = self.results.sample(
            frac=1,
            random_state=42,
        )

        individual, summary = (
            analysis.compute_paired_comparisons(
                shuffled
            )
        )

        self.assertEqual(len(individual), 180)
        self.assertEqual(len(summary), 18)

        row = summary.loc[
            (summary["metric"] == "exploitability_max")
            & (summary["budget_per_expert"] == 100)
            & (summary["first_method"] == "protorl")
            & (summary["second_method"] == "dqn")
        ].iloc[0]

        # ProtoRL is exactly one unit better than DQN.
        self.assertAlmostEqual(
            row["mean_difference"], -1.0
        )

        self.assertAlmostEqual(
            row["median_difference"], -1.0
        )

        self.assertAlmostEqual(row["ci_lower"], -1.0)
        self.assertAlmostEqual(row["ci_upper"], -1.0)

        self.assertEqual(row["wins"], 10)
        self.assertEqual(row["losses"], 0)
        self.assertEqual(row["ties"], 0)

    def test_wins_losses_and_ties(self):

        results = self.results.copy()

        for i, seed in enumerate(analysis.SEEDS):

            mask_dqn = (
                (results["seed"] == seed)
                & (results["method"] == "dqn")
                & (results["budget_per_expert"] == 100)
            )

            dqn_value = results.loc[
                mask_dqn, "exploitability_max"
            ].iloc[0]

            mask_proto = (
                (results["seed"] == seed)
                & (results["method"] == "protorl")
                & (results["budget_per_expert"] == 100)
            )

            # Four wins, three losses and three ties.
            difference = (
                -1.0 if i < 4
                else 1.0 if i < 7
                else 0.0
            )

            results.loc[
                mask_proto, "exploitability_max"
            ] = dqn_value + difference

        _, summary = analysis.compute_paired_comparisons(
            results
        )

        row = summary.loc[
            (summary["metric"] == "exploitability_max")
            & (summary["budget_per_expert"] == 100)
            & (summary["first_method"] == "protorl")
            & (summary["second_method"] == "dqn")
        ].iloc[0]

        self.assertEqual(row["wins"], 4)
        self.assertEqual(row["losses"], 3)
        self.assertEqual(row["ties"], 3)

        self.assertAlmostEqual(
            row["mean_difference"], -0.1
        )

    def test_exploration_diagnostics_not_duplicated(self):

        diagnostics, summary = (
            analysis.compute_exploration_diagnostics(
                self.results
            )
        )

        self.assertEqual(len(diagnostics), 80)
        self.assertEqual(len(summary), 8)

        self.assertFalse(
            diagnostics.duplicated([
                "seed", "method", "expert"
            ]).any()
        )

        uniform = summary.loc[
            (1, "uniform"),
            "normalized_actor_entropy",
        ]

        self.assertAlmostEqual(uniform["mean"], 1.0)

        seconds = summary.loc[
            (1, "protorl"),
            "exploration_seconds",
        ]

        self.assertAlmostEqual(seconds["mean"], 14.5)

    def test_inconsistent_exploration_diagnostic(self):

        results = self.results.copy()

        results.loc[
            results.index[0],
            "full_collection_exploration_seconds_p1",
        ] += 1.0

        with self.assertRaises(ValueError):

            analysis.compute_exploration_diagnostics(
                results
            )

    def test_expected_missing_sac_quantities(self):

        diagnostics, _ = (
            analysis.compute_exploration_diagnostics(
                self.results
            )
        )

        dqn = diagnostics.loc[
            diagnostics["method"] == "dqn"
        ]

        self.assertTrue(
            dqn["recent_actor_entropy"].isna().all()
        )

        self.assertTrue(
            dqn["final_alpha"].isna().all()
        )

        uniform = diagnostics.loc[
            diagnostics["method"] == "uniform"
        ]

        self.assertTrue(
            uniform["final_alpha"].isna().all()
        )

    def test_latex_number_formatting(self):

        self.assertEqual(
            tables.format_number(0.0),
            "0.0000",
        )

        self.assertEqual(
            tables.format_number(1e-8),
            r"$1.000\times10^{-8}$",
        )

        self.assertEqual(
            tables.format_number(-1e-8),
            r"$-1.000\times10^{-8}$",
        )

        self.assertEqual(
            tables.format_number(np.nan),
            "--",
        )

    def test_latex_table_export(self):

        summary = analysis.compute_descriptive_statistics(
            self.results
        )

        with tempfile.TemporaryDirectory() as directory:

            output = Path(directory)

            with patch.object(
                tables,
                "TABLE_DIR",
                output,
            ):

                tables.export_performance(
                    summary,
                    "exploitability_max",
                    "test.tex",
                )

            content = (
                output / "test.tex"
            ).read_text()

            self.assertIn(
                r"\begin{tabular}{rlrrr}",
                content,
            )

            self.assertIn(r"\toprule", content)
            self.assertIn(r"\midrule", content)
            self.assertIn(r"\bottomrule", content)
            self.assertIn(r"\end{tabular}", content)

            # One header row and twelve data rows.
            self.assertEqual(
                sum(
                    line.endswith(r"\\")
                    for line in content.splitlines()
                ),
                13,
            )


if __name__ == "__main__":
    unittest.main()

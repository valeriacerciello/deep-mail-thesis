
"""Regression tests for the shared Experiment 2 runner."""

import copy
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np
import torch

from thesis.experiments.experiment_02_discrete_protorl.run_experiment import (
    validate_config,
    derive_seed,
    coverage_statistics,
    save_exploration,
)

from thesis.algorithms.discrete_protorl.exploration import (
    ExpertExample,
    ExplorationResult,
)


class TestRunner(unittest.TestCase):

    def setUp(self):

        config_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "smoke.json"
        )

        with config_path.open() as file:
            self.config = json.load(file)

        self.result = ExplorationResult(
            expert_idx=1,
            examples=[
                ExpertExample(
                    state=torch.full(
                        (3, 32, 32),
                        state_idx / 10.0,
                        dtype=torch.float32,
                    ),
                    expert_action=torch.tensor(
                        i % 4,
                        dtype=torch.long,
                    ),
                    state_idx=state_idx,
                    episode_idx=i // 2,
                )
                for i, state_idx in enumerate(
                    [0, 1, 0, 2, 3]
                )
            ],
            training_metrics=[
                (3, {"critic_loss": 0.5})
            ],
        )

    def test_configuration_validation(self):
        """Accept supported configurations and reject invalid ones."""

        for protocol in ("cumulative", "independent"):

            config = copy.deepcopy(self.config)
            config["protocol"] = protocol

            validate_config(config)

        invalid_changes = [
            {"protocol": "unknown"},
            {"budgets": []},
            {"budgets": [16, 16]},
            {"budgets": [0]},
            {"seeds": [-1]},
            {"methods": ["unknown"]},
            {"bc": {"epochs": 0, "batch_size": 8}},
        ]

        for changes in invalid_changes:

            with self.subTest(changes=changes):

                config = {
                    **copy.deepcopy(self.config),
                    **changes,
                }

                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_seed_derivation(self):
        """Verify reproducible and separate random streams."""

        seed = 42

        streams = [
            derive_seed(seed, 0, 0),
            derive_seed(seed, 0, 1),
            derive_seed(seed, 1, 0),
            derive_seed(seed, 1, 1),
        ]

        self.assertEqual(
            len(set(streams)),
            4,
        )

        self.assertEqual(
            derive_seed(seed, 0, 0),
            streams[0],
        )

        self.assertNotEqual(
            derive_seed(seed, 0, 0, 16),
            derive_seed(seed, 0, 0, 32),
        )

    def test_prefix_coverage(self):
        """Compute coverage using only the requested prefix."""

        statistics = coverage_statistics(
            self.result,
            budget=3,
            num_states=10,
        )

        # Prefix: states [0, 1, 0].
        self.assertEqual(
            statistics["unique_states"],
            2,
        )

        self.assertAlmostEqual(
            statistics["state_coverage"],
            0.2,
        )

        self.assertAlmostEqual(
            statistics["unique_label_fraction"],
            2 / 3,
        )

        self.assertEqual(
            statistics["episodes"],
            2,
        )

        with self.assertRaises(ValueError):

            coverage_statistics(
                self.result,
                budget=6,
                num_states=10,
            )

    def test_dataset_persistence(self):
        """Verify that saved datasets preserve all expert examples."""

        with tempfile.TemporaryDirectory() as tmp:

            directory = Path(tmp)

            save_exploration(
                self.result,
                directory,
                seed=42,
                elapsed=1.5,
            )

            with np.load(
                directory / "expert_2_dataset.npz",
                allow_pickle=False,
            ) as data:

                self.assertEqual(
                    int(data["expert_idx"]),
                    1,
                )

                np.testing.assert_array_equal(
                    data["state_indices"],
                    [0, 1, 0, 2, 3],
                )

                np.testing.assert_array_equal(
                    data["expert_actions"],
                    [0, 1, 2, 3, 0],
                )

                np.testing.assert_array_equal(
                    data["episode_indices"],
                    [0, 0, 1, 1, 2],
                )

                expected_observations = torch.stack([
                    example.state
                    for example in self.result.examples
                ]).numpy()

                np.testing.assert_array_equal(
                    data["observations"],
                    expected_observations,
                )

            with (
                directory / "expert_2_exploration.json"
            ).open() as file:

                diagnostics = json.load(file)

            self.assertEqual(
                diagnostics["exploration_seed"],
                42,
            )

            self.assertEqual(
                diagnostics["num_examples"],
                5,
            )

            self.assertEqual(
                diagnostics["expert_idx"],
                1,
            )

            self.assertEqual(
                diagnostics["explorer_idx"],
                0,
            )

            self.assertEqual(
                diagnostics["training_metrics"],
                [[3, {"critic_loss": 0.5}]],
            )


if __name__ == "__main__":
    unittest.main()

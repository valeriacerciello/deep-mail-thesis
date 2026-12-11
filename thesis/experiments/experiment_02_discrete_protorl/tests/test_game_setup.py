
"""Tests for the shared MAIL game and expert setup."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import unittest
from unittest.mock import patch

import numpy as np

from thesis.experiments.experiment_02_discrete_protorl.game_setup import (
    build_game,
    validate_policy,
    compute_expert_policies,
)


class TestGameSetup(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.game = build_game()

    def test_original_game_configuration(self):
        """Verify the original MAIL environment configuration."""

        game = self.game

        self.assertEqual(game.num_states, 600)
        self.assertEqual(game.num_actions_p1, 4)
        self.assertEqual(game.num_actions_p2, 4)

        self.assertEqual(game.gamma, 0.9)
        self.assertEqual(game.horizon, 16)

        self.assertEqual(
            game.grid_game.reward_coordinates,
            [[0, 4]],
        )

        self.assertEqual(
            game.transitions.shape,
            (600, 4, 4, 600),
        )

        self.assertEqual(
            game.grid_game.all_states[
                game.initial_state_idx
            ],
            [[3, 0], [4, 1]],
        )

        expected_movements = [
            "left",
            "right",
            "up",
            "down",
        ]

        self.assertEqual(
            game.grid_game.get_player_0().movements,
            expected_movements,
        )

        self.assertEqual(
            game.grid_game.get_player_1().movements,
            expected_movements,
        )

    def test_initial_state_distribution(self):
        """Verify the deterministic initial-state distribution."""

        game = self.game

        expected = np.zeros(600)

        expected[game.initial_state_idx] = 1.0

        np.testing.assert_array_equal(
            game.initial_dist,
            expected,
        )

        for _ in range(20):

            self.assertEqual(
                game.sample_initial_state(),
                game.initial_state_idx,
            )

    def test_expert_solver_interface(self):
        """Verify the original equilibrium solver interface."""

        game = self.game

        # Distinct test policies for the two players.
        mu = np.tile(
            [0.4, 0.3, 0.2, 0.1],
            (600, 1),
        )

        nu = np.tile(
            [0.1, 0.2, 0.3, 0.4],
            (600, 1),
        )

        with patch(
            "thesis.experiments."
            "experiment_02_discrete_protorl."
            "game_setup.MarkovGameValueIteration"
        ) as mock_solver:

            instance = mock_solver.return_value

            instance.value_iteration.return_value = (
                None,
                mu,
                nu,
            )

            actual_mu, actual_nu = (
                compute_expert_policies(game)
            )

            mock_solver.assert_called_once()

            args, kwargs = mock_solver.call_args

            self.assertEqual(
                args[:3],
                (600, 4, 4),
            )

            self.assertIs(
                args[3],
                game.rewards,
            )

            self.assertIs(
                args[4],
                game.transitions,
            )

            self.assertEqual(
                kwargs,
                {"discount_factor": 0.9},
            )

            instance.value_iteration.assert_called_once_with(
                max_iterations=1000
            )

        # Preserve both expert policies without modification.
        np.testing.assert_array_equal(
            actual_mu,
            mu,
        )

        np.testing.assert_array_equal(
            actual_nu,
            nu,
        )

    def test_policy_validation(self):
        """Reject invalid expert probability tables."""

        valid_policy = np.full(
            (600, 4),
            0.25,
        )

        validate_policy(
            valid_policy,
            600,
            4,
        )

        wrong_shape = np.full(
            (600, 3),
            1 / 3,
        )

        wrong_sum = valid_policy.copy()
        wrong_sum[0] = [0.2, 0.2, 0.2, 0.2]

        negative = valid_policy.copy()
        negative[0] = [-0.1, 0.5, 0.3, 0.3]

        non_finite = valid_policy.copy()
        non_finite[0, 0] = np.nan

        for policy in (
            wrong_shape,
            wrong_sum,
            negative,
            non_finite,
        ):

            with self.assertRaises(ValueError):

                validate_policy(
                    policy,
                    600,
                    4,
                )


if __name__ == "__main__":
    unittest.main()

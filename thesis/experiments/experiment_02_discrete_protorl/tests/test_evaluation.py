
"""Analytical tests for zero-sum policy evaluation."""

import unittest
from types import SimpleNamespace

import numpy as np

from additional_experiments.utils import (
    calc_exploitability_true_both,
)

from thesis.experiments.experiment_02_discrete_protorl.evaluation import (
    evaluate_policy_pair,
)


class TestEvaluation(unittest.TestCase):

    def setUp(self):

        self.game = SimpleNamespace(
            num_states=1,
            num_actions_p1=2,
            num_actions_p2=2,
            rewards=np.array([
                [
                    [2.0, 0.0],
                    [3.0, 1.0],
                ]
            ]),
            transitions=np.ones((1, 2, 2, 1)),
            initial_dist=np.array([1.0]),
            gamma=0.5,
        )

        self.mu = np.array([[1.0, 0.0]])
        self.nu = np.array([[1.0, 0.0]])

    def test_analytical_values(self):
        """Verify both deviation gains and aggregate metrics."""

        result = evaluate_policy_pair(
            self.game,
            self.mu,
            self.nu,
        )

        expected = {
            "joint_value": 4.0,
            "best_response_mu": 6.0,
            "best_response_nu": 0.0,
            "deviation_gain_mu": 2.0,
            "deviation_gain_nu": 4.0,
            "exploitability_max": 4.0,
            "nash_gap": 6.0,
        }

        for name, value in expected.items():

            with self.subTest(metric=name):

                self.assertAlmostEqual(
                    getattr(result, name),
                    value,
                    delta=1e-5,
                )

    def test_original_mail_equivalence(self):
        """Preserve the corrected MAIL maximum exploitability."""

        mu = np.array([[0.7, 0.3]])
        nu = np.array([[0.4, 0.6]])

        result = evaluate_policy_pair(
            self.game,
            mu,
            nu,
        )

        reference = calc_exploitability_true_both(
            mu_pi=mu,
            nu_pi=nu,
            reward=self.game.rewards,
            transition=self.game.transitions,
            initial_dist=self.game.initial_dist,
            gamma=self.game.gamma,
        )

        self.assertAlmostEqual(
            result.exploitability_max,
            reference,
            places=10,
        )

    def test_equilibrium(self):
        """Both deviation gains must vanish at equilibrium."""

        # Action 1 is optimal for both players.
        mu = np.array([[0.0, 1.0]])
        nu = np.array([[0.0, 1.0]])

        result = evaluate_policy_pair(
            self.game,
            mu,
            nu,
        )

        self.assertAlmostEqual(
            result.joint_value,
            2.0,
            delta=1e-5,
        )

        for metric in (
            result.deviation_gain_mu,
            result.deviation_gain_nu,
            result.exploitability_max,
            result.nash_gap,
        ):

            self.assertAlmostEqual(
                metric,
                0.0,
                delta=1e-5,
            )

    def test_initial_state_distribution(self):
        """Evaluate using the supplied initial distribution."""

        # Two absorbing states with different reward scales.
        reward_matrix = self.game.rewards[0]

        rewards = np.stack([
            reward_matrix,
            2.0 * reward_matrix,
        ])

        transitions = np.zeros((2, 2, 2, 2))

        transitions[0, :, :, 0] = 1.0
        transitions[1, :, :, 1] = 1.0

        game = SimpleNamespace(
            num_states=2,
            num_actions_p1=2,
            num_actions_p2=2,
            rewards=rewards,
            transitions=transitions,
            initial_dist=np.array([0.25, 0.75]),
            gamma=0.5,
        )

        mu = np.tile(self.mu, (2, 1))
        nu = np.tile(self.nu, (2, 1))

        result = evaluate_policy_pair(
            game,
            mu,
            nu,
        )

        # Weighted reward scale:
        # 0.25 * 1 + 0.75 * 2 = 1.75
        expected = {
            "joint_value": 7.0,
            "deviation_gain_mu": 3.5,
            "deviation_gain_nu": 7.0,
            "exploitability_max": 7.0,
            "nash_gap": 10.5,
        }

        for name, value in expected.items():

            with self.subTest(metric=name):

                self.assertAlmostEqual(
                    getattr(result, name),
                    value,
                    delta=1e-5,
                )

    def test_invalid_policies(self):
        """Reject invalid probability tables."""

        invalid_policies = [
            np.array([[1.0]]),
            np.array([[0.2, 0.2]]),
            np.array([[-0.1, 1.1]]),
            np.array([[np.nan, 0.5]]),
        ]

        for policy in invalid_policies:

            with self.subTest(policy=policy):

                with self.assertRaises(ValueError):

                    evaluate_policy_pair(
                        self.game,
                        policy,
                        self.nu,
                    )

                with self.assertRaises(ValueError):

                    evaluate_policy_pair(
                        self.game,
                        self.mu,
                        policy,
                    )


if __name__ == "__main__":
    unittest.main()

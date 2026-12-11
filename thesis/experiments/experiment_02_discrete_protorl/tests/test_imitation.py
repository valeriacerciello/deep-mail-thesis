
"""Tests for the original MAIL behaviour-cloning integration."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from additional_experiments.bc import (
    BehavioralCloningSingleAgent,
)

from thesis.algorithms.discrete_protorl.exploration import (
    ExpertExample,
    ExplorationResult,
)

from thesis.algorithms.discrete_protorl.imitation import (
    train_bc_policy,
    train_bc_policies,
)

from thesis.algorithms.discrete_protorl.observation import (
    preprocess_bc,
)


class ControlledGrid:
    """Small deterministic grid interface for BC tests."""

    def __init__(self):

        self.all_states = list(range(6))

        # Different action counts help detect incorrect
        # association between expert and imitation policy.
        self.player_0 = SimpleNamespace(
            movements=["left", "right", "up", "down"]
        )

        self.player_1 = SimpleNamespace(
            movements=["left", "right", "up"]
        )

    def get_player_0(self):
        return self.player_0

    def get_player_1(self):
        return self.player_1

    def render(self, state):

        return np.full(
            (64, 64, 3),
            20 + state * 30,
            dtype=np.uint8,
        )


class TestImitation(unittest.TestCase):

    def setUp(self):

        self.grid = ControlledGrid()

        torch.manual_seed(42)

        self.result_p1 = self.make_result(
            expert_idx=0,
            num_examples=6,
        )

        self.result_p2 = self.make_result(
            expert_idx=1,
            num_examples=6,
        )

    def make_result(self, expert_idx, num_examples):

        players = (
            self.grid.get_player_0(),
            self.grid.get_player_1(),
        )

        num_actions = len(
            players[expert_idx].movements
        )

        examples = []

        for i in range(num_examples):

            state_idx = i % len(self.grid.all_states)

            state = preprocess_bc(
                self.grid.render(state=state_idx)
            )

            examples.append(
                ExpertExample(
                    state=state,
                    expert_action=torch.tensor(
                        i % num_actions,
                        dtype=torch.long,
                    ),
                    state_idx=state_idx,
                    episode_idx=0,
                )
            )

        return ExplorationResult(
            expert_idx=expert_idx,
            examples=examples,
            training_metrics=[],
        )

    def assert_valid_policy(self, policy, num_actions):
        """Verify a valid probability table."""

        self.assertEqual(
            policy.shape,
            (len(self.grid.all_states), num_actions),
        )

        self.assertTrue(
            np.isfinite(policy).all()
        )

        self.assertTrue(
            (policy >= 0).all()
        )

        np.testing.assert_allclose(
            policy.sum(axis=1),
            np.ones(len(self.grid.all_states)),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_original_bc_equivalence(self):
        """Compare integration with direct original MAIL BC."""

        budget = 4

        torch.manual_seed(123)

        actual = train_bc_policy(
            self.grid,
            self.result_p1,
            budget=budget,
            epochs=2,
            batch_size=2,
            device="cpu",
        )

        # Independently call the original BC implementation
        # with exactly the same initial random seed and data.
        torch.manual_seed(123)

        learner = BehavioralCloningSingleAgent(
            num_states=6,
            num_actions=4,
            cnn_policy=True,
        )

        reference_dataset = (
            self.result_p1.to_bc_dataset()[:budget]
        )

        reference_net, reference_loss = learner.train(
            reference_dataset,
            epochs=2,
            batch_size=2,
            device="cpu",
        )

        expected_policy = np.zeros((6, 4))

        for state_idx in range(6):

            obs = preprocess_bc(
                self.grid.render(state=state_idx)
            ).unsqueeze(0)

            expected_policy[state_idx] = (
                reference_net.get_action_probs(obs)
                .cpu()
                .numpy()
            )

        np.testing.assert_allclose(
            actual.policy_table,
            expected_policy,
            rtol=1e-6,
            atol=1e-7,
        )

        self.assertAlmostEqual(
            actual.final_minibatch_loss,
            reference_loss,
            places=6,
        )

        self.assertEqual(
            actual.num_examples,
            budget,
        )

        # Selecting a subset must not remove collected data.
        self.assertEqual(
            len(self.result_p1.examples),
            6,
        )

        self.assert_valid_policy(
            actual.policy_table,
            num_actions=4,
        )

    def test_matched_budget_and_player_order(self):
        """Train both experts using equal numbers of labels."""

        # Deliberately supply player 2 before player 1.
        player_1, player_2 = train_bc_policies(
            self.grid,
            self.result_p2,
            self.result_p1,
            budget=4,
            epochs=1,
            batch_size=2,
            device="cpu",
        )

        self.assertEqual(
            player_1.expert_idx,
            0,
        )

        self.assertEqual(
            player_2.expert_idx,
            1,
        )

        self.assertEqual(
            player_1.num_examples,
            4,
        )

        self.assertEqual(
            player_2.num_examples,
            4,
        )

        self.assert_valid_policy(
            player_1.policy_table,
            num_actions=4,
        )

        self.assert_valid_policy(
            player_2.policy_table,
            num_actions=3,
        )

        self.assertTrue(
            math.isfinite(player_1.final_minibatch_loss)
        )

        self.assertTrue(
            math.isfinite(player_2.final_minibatch_loss)
        )

    def test_invalid_budget(self):
        """Reject unavailable data budgets before training."""

        for budget in (0, -1, 7):

            with self.subTest(budget=budget):

                with self.assertRaises(ValueError):

                    train_bc_policy(
                        self.grid,
                        self.result_p1,
                        budget=budget,
                        epochs=1,
                        device="cpu",
                    )

        short_result = self.make_result(
            expert_idx=1,
            num_examples=2,
        )

        # Neither policy should be trained if one expert
        # has insufficient data.
        with patch(
            "thesis.algorithms.discrete_protorl."
            "imitation.train_bc_policy"
        ) as mock_train:

            with self.assertRaises(ValueError):

                train_bc_policies(
                    self.grid,
                    self.result_p1,
                    short_result,
                    budget=4,
                    epochs=1,
                    device="cpu",
                )

            mock_train.assert_not_called()

    def test_duplicate_expert_identity(self):
        """Reject two results belonging to the same expert."""

        with self.assertRaises(ValueError):

            train_bc_policies(
                self.grid,
                self.result_p1,
                self.result_p1,
                budget=4,
                epochs=1,
                device="cpu",
            )

    def test_invalid_training_configuration(self):
        """Reject invalid BC training parameters."""

        configurations = [
            {"epochs": 0},
            {"epochs": -1},
            {"batch_size": 0},
        ]

        for changes in configurations:

            with self.subTest(changes=changes):

                config = {
                    "budget": 4,
                    "epochs": 1,
                    "batch_size": 2,
                    "device": "cpu",
                    **changes,
                }

                with self.assertRaises(ValueError):

                    train_bc_policy(
                        self.grid,
                        self.result_p1,
                        **config,
                    )


if __name__ == "__main__":
    unittest.main()

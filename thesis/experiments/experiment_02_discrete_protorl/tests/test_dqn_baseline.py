
"""Tests for the fixed-budget DQN-Explore baseline."""

import math
import random
import unittest

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from additional_experiments.deep_mail import (
    DQN,
    DeepWARMMAIL,
)

from thesis.algorithms.discrete_protorl.induced_mdp import (
    InducedGridMDP,
)

from thesis.algorithms.discrete_protorl.observation import (
    preprocess_bc,
)

from thesis.experiments.experiment_02_discrete_protorl.dqn_baseline import (
    collect_dqn_expert_data,
)


class ControlledGrid:
    """Small deterministic game for baseline tests."""

    def __init__(self):

        self.all_states = list(range(3))

        movements = [
            "left",
            "right",
            "up",
            "down",
        ]

        self.player_0 = SimpleNamespace(
            movements=movements
        )

        self.player_1 = SimpleNamespace(
            movements=movements
        )

        # No reachable goal in this controlled game.
        self.reward_coordinates = [[9, 9]]

    def get_player_0(self):
        return self.player_0

    def get_player_1(self):
        return self.player_1

    def render(self, state):

        return np.full(
            (64, 64, 3),
            20 + state * 40,
            dtype=np.uint8,
        )

    def map_state_idx_to_state(self, state):

        return [
            [0, state],
            [1, state],
        ]


class RecordingMDP(InducedGridMDP):
    """Record executed transitions for independent validation."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.executed_transitions = []

    def step(self, action):

        result = super().step(action)

        self.executed_transitions.append(
            (action, result)
        )

        return result


class TestDQNBaseline(unittest.TestCase):

    def setUp(self):

        self.grid = ControlledGrid()

        self.transitions = np.zeros(
            (3, 4, 4, 3),
            dtype=np.float64,
        )

        # Deterministic dynamics depending on both actions.
        for state in range(3):

            for a1 in range(4):

                for a2 in range(4):

                    next_state = (
                        state + a1 + 2 * a2 + 1
                    ) % 3

                    self.transitions[
                        state,
                        a1,
                        a2,
                        next_state,
                    ] = 1.0

        self.mu_E = np.tile(
            [0.4, 0.3, 0.2, 0.1],
            (3, 1),
        )

        self.nu_E = np.tile(
            [0.1, 0.2, 0.3, 0.4],
            (3, 1),
        )

        self.config = {
            "budget": 5,
            "device": "cpu",
            "hidden_dim": 4,
            "replay_capacity": 4,
            "batch_size": 3,
            "gamma": 0.9,
            "lr": 1e-3,
            "tau": 0.005,
            "beta": 0.1,
            "temperature": 1.0,
            "gradient_steps": 1,
            "t_max": 1,
        }

    def set_seed(self, seed=42):

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def make_env(self, explorer_idx):

        expert = (
            self.nu_E
            if explorer_idx == 0
            else self.mu_E
        )

        return RecordingMDP(
            grid_game=self.grid,
            transition_P=self.transitions,
            expert_policy=expert,
            explorer_idx=explorer_idx,
            initial_state_sampler=lambda: 0,
            horizon=2,
        )

    def collect(self, env, **changes):

        config = {
            **self.config,
            **changes,
        }

        return collect_dqn_expert_data(
            env,
            **config,
        )

    def test_exact_budget_both_roles(self):
        """Verify exact budgets and trajectory-level updates."""

        for explorer_idx in (0, 1):

            with self.subTest(
                explorer_idx=explorer_idx
            ):

                self.set_seed()

                env = self.make_env(explorer_idx)

                result = self.collect(env)

                self.assertEqual(
                    result.expert_idx,
                    1 - explorer_idx,
                )

                self.assertEqual(
                    len(result.examples),
                    5,
                )

                self.assertEqual(
                    len(env.executed_transitions),
                    5,
                )

                self.assertEqual(
                    [
                        example.episode_idx
                        for example in result.examples
                    ],
                    [0, 0, 1, 1, 2],
                )

                # Trajectory lengths: 2, 2, 1.
                metrics = [
                    values
                    for _, values in result.training_metrics
                ]

                self.assertEqual(
                    [
                        m["trajectory_length"]
                        for m in metrics
                    ],
                    [2, 2, 1],
                )

                self.assertEqual(
                    [
                        m["replay_size"]
                        for m in metrics
                    ],
                    [2, 4, 4],
                )

                # The first trajectory has insufficient
                # replay data for gradient updates.
                self.assertEqual(
                    [
                        m["gradient_steps"]
                        for m in metrics
                    ],
                    [0, 1, 1],
                )

                self.assertEqual(
                    [
                        m["outer_iteration"]
                        for m in metrics
                    ],
                    [0, 1, 2],
                )

                for example, (action, transition) in zip(
                    result.examples,
                    env.executed_transitions,
                ):

                    self.assertEqual(
                        example.state_idx,
                        transition.state_idx,
                    )

                    self.assertEqual(
                        example.expert_action.item(),
                        transition.expert_action,
                    )

                    torch.testing.assert_close(
                        example.state,
                        preprocess_bc(
                            self.grid.render(
                                example.state_idx
                            )
                        ),
                    )

                for _, values in result.training_metrics:

                    for value in values.values():
                        self.assertTrue(
                            math.isfinite(value)
                        )

    def test_logdet_threshold(self):
        """Verify the original uncertainty stopping criterion."""

        self.set_seed()

        env = self.make_env(explorer_idx=0)

        # Each transition contributes phi * phi^T = 1.
        def constant_features(model, states, actions):

            return states.new_ones(
                (states.shape[0], 1)
            )

        with patch.object(
            DQN,
            "_get_inner_layers_embedding",
            constant_features,
        ), patch.object(
            DQN,
            "train_on_replay_buffer",
        ):

            result = self.collect(
                env,
                hidden_dim=1,
                beta=1.0,
                replay_capacity=8,
                t_max=100,
            )

        metrics = [
            values
            for _, values in result.training_metrics
        ]

        # First outer iteration:
        # Lambda = 1 + 2 = 3.
        # log(3) > log(2), so a new outer iteration begins.
        #
        # Second outer iteration:
        # Lambda starts at 3 and increases to 5.
        # log(5/3) < log(2), so collection continues.

        self.assertEqual(
            [
                m["outer_iteration"]
                for m in metrics
            ],
            [0, 1, 1],
        )

        self.assertAlmostEqual(
            metrics[0]["logdet_increase"],
            math.log(3.0),
            places=6,
        )

        self.assertAlmostEqual(
            metrics[1]["logdet_increase"],
            math.log(5.0 / 3.0),
            places=6,
        )

    def test_original_player_1_equivalence(self):
        """Compare against the corrected original MAIL implementation."""

        self.set_seed(123)

        reference = DeepWARMMAIL(
            K=2,
            num_states=3,
            num_actions_p1=4,
            num_actions_p2=4,
            expert_policy_p1=self.mu_E,
            expert_policy_p2=self.nu_E,
            transition_P=self.transitions,
            initial_state_sampler=lambda: 0,
            image_size=32,
            in_channels=3,
            grid_game=self.grid,
            dqn_hidden_dim=4,
            replay_buffer_capacity=8,
            batch_size=2,
            gamma=0.9,
            lr=1e-3,
            tau=0.005,
            beta=0.1,
            temperature=1.0,
            bc_cnn=True,
            device="cpu",
            save_buffers=False,
        )

        # The original implementation collects two
        # trajectories of length two for each player.
        reference.run(
            horizon=2,
            epochs=1,
            gradient_steps=1,
            t_max=1,
        )

        reference_transitions = (
            reference.trajectory_buffer_p1
            .get_all_transitions()
        )

        self.assertEqual(
            len(reference_transitions),
            4,
        )

        # Start the fixed-budget implementation
        # with the same seed and DQN configuration.
        self.set_seed(123)

        env = self.make_env(explorer_idx=0)

        actual = self.collect(
            env,
            budget=4,
            replay_capacity=8,
            batch_size=2,
            t_max=1,
        )

        for example, executed, expected in zip(
            actual.examples,
            env.executed_transitions,
            reference_transitions,
        ):

            action, transition = executed

            self.assertEqual(
                action,
                expected.action.item(),
            )

            self.assertEqual(
                example.state_idx,
                expected.state_idx,
            )

            self.assertEqual(
                example.expert_action.item(),
                expected.expert_action.item(),
            )

            torch.testing.assert_close(
                example.state,
                expected.state,
            )

        # Independently compare the exploration reward
        # averaged over each original trajectory.
        reference_trajectories = (
            reference.trajectory_buffer_p1
            .get_trajectories()
        )

        for (_, metrics), trajectory in zip(
            actual.training_metrics,
            reference_trajectories,
        ):

            expected_reward = np.mean([
                transition.reward.item()
                for transition in trajectory
            ])

            self.assertAlmostEqual(
                metrics["intrinsic_reward_mean"],
                expected_reward,
                places=6,
            )

    def test_prefix_consistency(self):
        """Verify that increasing the budget preserves earlier data."""

        self.set_seed(123)

        short_env = self.make_env(explorer_idx=0)

        short = self.collect(
            short_env,
            budget=3,
        )

        self.set_seed(123)

        long_env = self.make_env(explorer_idx=0)

        long = self.collect(
            long_env,
            budget=7,
        )

        for a, b in zip(
            short.examples,
            long.examples[:3],
        ):

            self.assertEqual(
                a.state_idx,
                b.state_idx,
            )

            self.assertEqual(
                a.expert_action.item(),
                b.expert_action.item(),
            )

            torch.testing.assert_close(
                a.state,
                b.state,
                rtol=0,
                atol=0,
            )

        self.assertEqual(
            [
                action
                for action, _ in short_env.executed_transitions
            ],
            [
                action
                for action, _ in long_env.executed_transitions[:3]
            ],
        )

    def test_invalid_configuration(self):
        """Reject invalid DQN baseline parameters."""

        configurations = [
            {"budget": 0},
            {"beta": 0.0},
            {"temperature": 0.0},
            {"batch_size": 0},
            {"gradient_steps": 0},
            {"replay_capacity": 2},
            {"t_max": 0},
            {"gamma": 1.5},
        ]

        for changes in configurations:

            with self.subTest(changes=changes):

                env = self.make_env(explorer_idx=0)

                with self.assertRaises(ValueError):

                    self.collect(
                        env,
                        **changes,
                    )

                # Invalid settings must not consume expert labels.
                self.assertEqual(
                    len(env.executed_transitions),
                    0,
                )


if __name__ == "__main__":
    unittest.main()

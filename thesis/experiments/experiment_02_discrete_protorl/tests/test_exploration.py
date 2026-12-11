
"""Tests for fixed-budget expert-data collection."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from thesis.algorithms.discrete_protorl.exploration import (
    collect_expert_data,
)

from thesis.algorithms.discrete_protorl.induced_mdp import (
    StepResult,
)

from thesis.algorithms.discrete_protorl.replay_buffer import (
    ReplayBuffer,
)

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
    preprocess_bc,
)


class ControlledMDP:
    """Deterministic environment for testing collection logic."""

    def __init__(self, events, expert_idx=1):

        self.events = events
        self.expert_idx = expert_idx
        self.num_actions = 4

        self.reset_count = 0
        self.total_steps = 0
        self.episode_steps = 0
        self.state_idx = None

    def observe(self, state_idx):

        return np.full(
            (64, 64, 3),
            20 + state_idx,
            dtype=np.uint8,
        )

    def reset(self):

        self.reset_count += 1
        self.episode_steps = 0
        self.state_idx = 0

        return self.observe(0), 0

    def step(self, action):

        self.events.append(
            ("step", action)
        )

        current_state = self.state_idx

        self.total_steps += 1
        self.episode_steps += 1
        self.state_idx += 1

        return StepResult(
            observation=self.observe(self.state_idx),
            state_idx=current_state,
            next_state_idx=self.state_idx,
            expert_action=(current_state + 2) % 4,
            expert_reached_goal=(self.total_steps == 2),
            horizon_reached=(self.episode_steps >= 3),
        )


class ControlledAgent:
    """Agent that records action selections and learning calls."""

    def __init__(self, events):

        self.events = events
        self.num_actions = 4
        self.num_seed_steps = 2

        self.training = True

    def train(self, training=True):

        self.training = training

    def act(self, obs, sample=False):

        self.events.append(
            ("act", sample, self.training)
        )

        return 3

    def update(self, replay_buffer, step):

        self.events.append(
            ("update", step, len(replay_buffer))
        )

        if len(replay_buffer) < self.num_seed_steps:
            return None

        return {"critic_loss": 0.5}


class TestExploration(unittest.TestCase):

    def setUp(self):

        self.events = []

        self.env = ControlledMDP(
            self.events
        )

        self.agent = ControlledAgent(
            self.events
        )

        self.buffer = ReplayBuffer(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            capacity=3,
            device="cpu",
        )

    def collect(self, budget=6, num_random_steps=2):

        return collect_expert_data(
            self.env,
            self.agent,
            self.buffer,
            budget=budget,
            num_random_steps=num_random_steps,
        )

    def test_exact_budget(self):
        """Every interaction produces exactly one expert label."""

        result = self.collect(budget=6)

        self.assertEqual(
            self.env.total_steps,
            6,
        )

        self.assertEqual(
            len(result.examples),
            6,
        )

        self.assertEqual(
            result.expert_idx,
            1,
        )

        # The replay buffer has overwritten old transitions,
        # but no expert-labelled examples have been discarded.
        self.assertEqual(
            len(self.buffer),
            3,
        )

    def test_pretransition_labels(self):
        """Verify correct alignment of observations and expert actions."""

        result = self.collect(budget=6)

        expected_states = [0, 1, 0, 1, 2, 0]

        expected_actions = [2, 3, 2, 3, 0, 2]

        for example, state_idx, expert_action in zip(
            result.examples,
            expected_states,
            expected_actions,
        ):

            self.assertEqual(
                example.state_idx,
                state_idx,
            )

            self.assertEqual(
                example.expert_action.item(),
                expert_action,
            )

            expected_obs = preprocess_bc(
                self.env.observe(state_idx)
            )

            torch.testing.assert_close(
                example.state,
                expected_obs,
            )

    def test_episode_resets(self):
        """Verify resets after goal termination and horizon truncation."""

        result = self.collect(budget=6)

        # First episode: two steps, goal reached.
        # Second episode: three steps, horizon reached.
        # Third episode: one step, budget exhausted.

        self.assertEqual(
            self.env.reset_count,
            3,
        )

        episode_indices = [
            example.episode_idx
            for example in result.examples
        ]

        self.assertEqual(
            episode_indices,
            [0, 0, 1, 1, 1, 2],
        )

    def test_no_reset_after_budget(self):
        """Do not reset when termination coincides with budget exhaustion."""

        result = self.collect(budget=2)

        self.assertEqual(
            len(result.examples),
            2,
        )

        self.assertEqual(
            self.env.total_steps,
            2,
        )

        self.assertEqual(
            self.env.reset_count,
            1,
        )

    def test_action_selection_and_update_order(self):
        """Preserve the original ProtoRL training-loop order."""

        with patch.object(
            np.random,
            "randint",
            side_effect=[1, 2],
        ):

            result = self.collect(
                budget=4,
                num_random_steps=2,
            )

        expected_events = [
            ("update", 0, 0),
            ("step", 1),

            ("update", 1, 1),
            ("step", 2),

            ("act", True, False),
            ("update", 2, 2),
            ("step", 3),

            ("act", True, False),
            ("update", 3, 3),
            ("step", 3),
        ]

        self.assertEqual(
            self.events,
            expected_events,
        )

        self.assertTrue(
            self.agent.training
        )

        self.assertEqual(
            result.training_metrics,
            [
                (2, {"critic_loss": 0.5}),
                (3, {"critic_loss": 0.5}),
            ],
        )

    def test_bc_dataset_format(self):
        """Verify the original CNN-based BC dataset format."""

        result = self.collect(budget=4)

        dataset = result.to_bc_dataset()

        self.assertEqual(len(dataset), 4)

        for state, expert_action in dataset:

            self.assertEqual(
                tuple(state.shape),
                OBS_SHAPE,
            )

            self.assertEqual(
                state.dtype,
                torch.float32,
            )

            self.assertEqual(
                expert_action.dtype,
                torch.int64,
            )

            self.assertEqual(
                expert_action.ndim,
                0,
            )

            self.assertEqual(
                state.device.type,
                "cpu",
            )

    def test_expert_identity(self):
        """Verify correct identification of either fixed expert."""

        self.env.expert_idx = 0

        result = self.collect(budget=3)

        self.assertEqual(
            result.expert_idx,
            0,
        )

    def test_invalid_configuration(self):
        """Reject invalid budgets and incompatible buffers."""

        with self.assertRaises(ValueError):
            self.collect(budget=0)

        with self.assertRaises(ValueError):
            self.collect(num_random_steps=-1)

        self.agent.num_seed_steps = 4

        with self.assertRaises(ValueError):
            self.collect(budget=6)

        self.agent.num_seed_steps = 2

        self.collect(budget=1)

        # Independent exploration runs require fresh buffers.
        with self.assertRaises(ValueError):
            self.collect(budget=1)


if __name__ == "__main__":
    unittest.main()

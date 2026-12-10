
"""Tests for the induced MAIL environment used in Experiment 2."""

import os
import unittest

# Headless rendering on the remote machine.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from environments.grid_world import (
    GridZeroSum,
    convert_gridzero_to_markov_game,
)
from environments.player import Player

from thesis.algorithms.discrete_protorl.induced_mdp import (
    InducedGridMDP,
)


class TestInducedGridMDP(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Reproduce the original MAIL game configuration."""

        movements = ["left", "right", "up", "down"]

        cls.grid_game = GridZeroSum(
            length=5,
            width=5,
            players=[
                Player(position=None, movements=movements),
                Player(position=None, movements=movements),
            ],
            reward_coordinates=[[0, 4]],
            reward_value=1,
            gamma=0.9,
            starting_state=[[3, 0], [4, 1]],
        )

        _, cls.transitions, cls.game_params = (
            convert_gridzero_to_markov_game(cls.grid_game)
        )

        cls.num_states = cls.game_params["num_states"]

    def make_env(
        self,
        explorer_idx=0,
        expert_action=1,
        initial_state=None,
        horizon=16,
    ):
        """Create an environment with a deterministic expert."""

        if initial_state is None:
            initial_state = [[3, 0], [4, 1]]

        initial_state_idx = self.grid_game.all_states.index(
            initial_state
        )

        # Deterministic expert: always select expert_action.
        expert_policy = np.zeros((self.num_states, 4))
        expert_policy[:, expert_action] = 1.0

        return InducedGridMDP(
            grid_game=self.grid_game,
            transition_P=self.transitions,
            expert_policy=expert_policy,
            explorer_idx=explorer_idx,
            initial_state_sampler=lambda: initial_state_idx,
            horizon=horizon,
        )

    def test_reset(self):
        env = self.make_env()
        _, state_idx = env.reset()

        self.assertEqual(
            self.grid_game.all_states[state_idx],
            [[3, 0], [4, 1]],
        )
        self.assertEqual(env.episode_steps, 0)
        self.assertFalse(env.episode_done)

    def test_rgb_observation(self):
        env = self.make_env()
        obs, state_idx = env.reset()

        self.assertEqual(obs.ndim, 3)
        self.assertEqual(obs.shape[-1], 3)
        self.assertEqual(obs.dtype, np.uint8)
        self.assertGreaterEqual(obs.min(), 0)
        self.assertLessEqual(obs.max(), 255)

        expected = self.grid_game.render(state=state_idx)

        np.testing.assert_array_equal(obs, expected)

    def test_player_1_exploration(self):
        # P1 explores: up.
        # P2 expert: right.
        env = self.make_env(
            explorer_idx=0,
            expert_action=1,
        )

        _, initial_idx = env.reset()
        result = env.step(2)

        expected_state = [[2, 0], [4, 2]]

        self.assertEqual(
            self.grid_game.all_states[result.next_state_idx],
            expected_state,
        )
        self.assertEqual(result.state_idx, initial_idx)
        self.assertEqual(result.expert_action, 1)
        self.assertFalse(result.done)

    def test_player_2_exploration(self):
        # P1 expert: right.
        # P2 explores: left.
        env = self.make_env(
            explorer_idx=1,
            expert_action=1,
        )

        _, initial_idx = env.reset()
        result = env.step(0)

        expected_state = [[3, 1], [4, 0]]

        self.assertEqual(
            self.grid_game.all_states[result.next_state_idx],
            expected_state,
        )
        self.assertEqual(result.state_idx, initial_idx)
        self.assertEqual(result.expert_action, 1)
        self.assertFalse(result.done)

    def test_expert_policy_at_current_state(self):
        env = self.make_env(expert_action=1)

        _, initial_idx = env.reset()

        # First step: expert moves right.
        first = env.step(2)

        # At the newly visited state, expert must move left.
        env.expert_policy[first.next_state_idx] = [1, 0, 0, 0]

        second = env.step(2)

        self.assertEqual(first.state_idx, initial_idx)
        self.assertEqual(first.expert_action, 1)

        self.assertEqual(
            second.state_idx,
            first.next_state_idx,
        )
        self.assertEqual(second.expert_action, 0)

        self.assertEqual(
            self.grid_game.all_states[second.next_state_idx],
            [[1, 0], [4, 1]],
        )

    def test_expert_reaches_goal(self):
        env = self.make_env(
            explorer_idx=0,
            expert_action=1,
            initial_state=[[3, 0], [0, 3]],
        )

        env.reset()
        result = env.step(2)

        self.assertEqual(
            self.grid_game.all_states[result.next_state_idx],
            [[2, 0], [0, 4]],
        )
        self.assertTrue(result.expert_reached_goal)
        self.assertFalse(result.horizon_reached)
        self.assertTrue(result.done)

    def test_explorer_reaches_goal(self):
        env = self.make_env(
            explorer_idx=0,
            expert_action=0,
            initial_state=[[0, 3], [4, 1]],
        )

        env.reset()
        result = env.step(1)

        self.assertEqual(
            self.grid_game.all_states[result.next_state_idx],
            [[0, 4], [4, 0]],
        )
        self.assertFalse(result.expert_reached_goal)
        self.assertFalse(result.horizon_reached)
        self.assertFalse(result.done)

    def test_horizon(self):
        env = self.make_env(
            expert_action=0,
            horizon=2,
        )

        env.reset()

        first = env.step(2)
        second = env.step(2)

        self.assertFalse(first.done)
        self.assertFalse(second.expert_reached_goal)
        self.assertTrue(second.horizon_reached)
        self.assertTrue(second.done)
        self.assertEqual(env.episode_steps, 2)

    def test_reset_after_termination(self):
        env = self.make_env(horizon=1)

        _, initial_idx = env.reset()
        result = env.step(2)

        self.assertTrue(result.done)

        # A terminated trajectory must be reset.
        with self.assertRaises(RuntimeError):
            env.step(2)

        _, reset_idx = env.reset()

        self.assertEqual(reset_idx, initial_idx)
        self.assertEqual(env.episode_steps, 0)
        self.assertFalse(env.episode_done)


if __name__ == "__main__":
    unittest.main()

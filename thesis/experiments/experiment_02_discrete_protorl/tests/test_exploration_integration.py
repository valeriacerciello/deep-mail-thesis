
"""Real gridworld integration tests for discrete ProtoRL."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import math
import unittest

import numpy as np
import torch

from environments.grid_world import (
    GridZeroSum,
    convert_gridzero_to_markov_game,
)

from environments.player import Player

from thesis.algorithms.discrete_protorl.induced_mdp import (
    InducedGridMDP,
)

from thesis.algorithms.discrete_protorl.agent import (
    ProtoAgent,
)

from thesis.algorithms.discrete_protorl.replay_buffer import (
    ReplayBuffer,
)

from thesis.algorithms.discrete_protorl.exploration import (
    collect_expert_data,
)

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
    preprocess_bc,
    preprocess_protorl,
)


class TestExplorationIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        movements = [
            "left",
            "right",
            "up",
            "down",
        ]

        cls.initial_state = [
            [3, 0],
            [4, 1],
        ]

        cls.grid_game = GridZeroSum(
            length=5,
            width=5,
            players=[
                Player(
                    position=None,
                    movements=movements,
                ),
                Player(
                    position=None,
                    movements=movements,
                ),
            ],
            reward_coordinates=[[0, 4]],
            reward_value=1,
            gamma=0.9,
            starting_state=cls.initial_state,
        )

        _, cls.transitions, _ = (
            convert_gridzero_to_markov_game(
                cls.grid_game
            )
        )

        cls.num_states = len(
            cls.grid_game.all_states
        )

        cls.initial_state_idx = (
            cls.grid_game.all_states.index(
                cls.initial_state
            )
        )

    def run_exploration(self, explorer_idx):

        torch.manual_seed(42)
        np.random.seed(42)

        budget = 20

        # Synthetic stochastic expert for integration testing.
        expert_policy = np.full(
            (self.num_states, 4),
            0.25,
        )

        env = InducedGridMDP(
            grid_game=self.grid_game,
            transition_P=self.transitions,
            expert_policy=expert_policy,
            explorer_idx=explorer_idx,
            initial_state_sampler=lambda: self.initial_state_idx,
            horizon=16,
        )

        agent = ProtoAgent(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            device="cpu",
            batch_size=8,
            num_seed_steps=8,
            discount=0.9,
            discount_mode="constant",
            augmentation_padding=2,
            target_entropy=1.0,
            proj_dim=16,
            pred_dim=32,
            feature_dim=16,
            hidden_dim=32,
            hidden_depth=2,
            num_protos=4,
            queue_size=16,
            topk=3,
            lr=1e-3,
        )

        buffer = ReplayBuffer(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            capacity=32,
            device="cpu",
        )

        actor_before = [
            parameter.detach().clone()
            for parameter in agent.actor.parameters()
        ]

        result = collect_expert_data(
            env,
            agent,
            buffer,
            budget=budget,
            num_random_steps=8,
        )

        # Check expert identity and exact data budget.
        self.assertEqual(
            result.expert_idx,
            1 - explorer_idx,
        )

        self.assertEqual(
            len(result.examples),
            budget,
        )

        self.assertEqual(
            len(result.to_bc_dataset()),
            budget,
        )

        self.assertEqual(
            len(buffer),
            budget,
        )

        # No updates during the first eight steps.
        self.assertEqual(
            [step for step, _ in result.training_metrics],
            list(range(8, 20)),
        )

        # Verify scheduled representation and actor updates.
        repr_steps = [
            step
            for step, metrics in result.training_metrics
            if "repr_loss" in metrics
        ]

        actor_steps = [
            step
            for step, metrics in result.training_metrics
            if "actor_loss" in metrics
        ]

        self.assertEqual(
            repr_steps,
            [8, 10, 12, 14, 16, 18],
        )

        self.assertEqual(
            actor_steps,
            [8, 10, 12, 14, 16, 18],
        )

        # Verify that learning actually changed the actor.
        self.assertTrue(
            any(
                not torch.equal(
                    parameter.detach(),
                    before,
                )
                for parameter, before in zip(
                    agent.actor.parameters(),
                    actor_before,
                )
            )
        )

        # Verify numerical stability.
        for _, metrics in result.training_metrics:

            for value in metrics.values():
                self.assertTrue(math.isfinite(value))

        # Verify every collected transition against
        # the original MAIL transition matrix.
        for i, example in enumerate(result.examples):

            with self.subTest(
                explorer_idx=explorer_idx,
                step=i,
            ):

                state_idx = example.state_idx

                explorer_action = int(
                    buffer.actions[i, 0]
                )

                expert_action = int(
                    example.expert_action.item()
                )

                self.assertIn(
                    explorer_action,
                    range(4),
                )

                self.assertIn(
                    expert_action,
                    range(4),
                )

                if explorer_idx == 0:

                    action_p1 = explorer_action
                    action_p2 = expert_action

                else:

                    action_p1 = expert_action
                    action_p2 = explorer_action

                transition_probs = self.transitions[
                    state_idx,
                    action_p1,
                    action_p2,
                ]

                # Original gridworld dynamics are deterministic.
                next_state_idx = int(
                    np.argmax(transition_probs)
                )

                self.assertAlmostEqual(
                    float(transition_probs[next_state_idx]),
                    1.0,
                )

                # Check that BC stores the current observation.
                raw_obs = self.grid_game.render(
                    state=state_idx
                )

                torch.testing.assert_close(
                    example.state,
                    preprocess_bc(raw_obs),
                )

                # Check the current ProtoRL observation.
                np.testing.assert_array_equal(
                    buffer.obses[i],
                    preprocess_protorl(raw_obs),
                )

                # Check the next ProtoRL observation.
                next_raw_obs = self.grid_game.render(
                    state=next_state_idx
                )

                np.testing.assert_array_equal(
                    buffer.next_obses[i],
                    preprocess_protorl(next_raw_obs),
                )

                next_coordinates = (
                    self.grid_game.map_state_idx_to_state(
                        next_state_idx
                    )
                )

                expert_reached_goal = (
                    next_coordinates[1 - explorer_idx]
                    in self.grid_game.reward_coordinates
                )

                self.assertEqual(
                    bool(buffer.expert_reached_goals[i, 0]),
                    expert_reached_goal,
                )

                # Check continuity or reset between transitions.
                if i + 1 < budget:

                    next_example = result.examples[i + 1]

                    done = (
                        buffer.expert_reached_goals[i, 0]
                        or buffer.horizon_reached[i, 0]
                    )

                    if done:

                        self.assertEqual(
                            next_example.state_idx,
                            self.initial_state_idx,
                        )

                        self.assertEqual(
                            next_example.episode_idx,
                            example.episode_idx + 1,
                        )

                    else:

                        self.assertEqual(
                            next_example.state_idx,
                            next_state_idx,
                        )

                        self.assertEqual(
                            next_example.episode_idx,
                            example.episode_idx,
                        )

    def test_player_1_exploration(self):
        """Real ProtoRL explorer against a fixed player 2."""

        self.run_exploration(explorer_idx=0)

    def test_player_2_exploration(self):
        """Real ProtoRL explorer against a fixed player 1."""

        self.run_exploration(explorer_idx=1)


if __name__ == "__main__":
    unittest.main()

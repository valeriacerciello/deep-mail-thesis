
"""Shared MAIL game and expert setup for Experiment 2."""

from dataclasses import dataclass

import numpy as np

from environments.grid_world import (
    GridZeroSum,
    convert_gridzero_to_markov_game,
)

from environments.player import Player
from game_solver import MarkovGameValueIteration


@dataclass
class GameSetup:
    """Original MAIL game configuration."""

    grid_game: GridZeroSum
    rewards: np.ndarray
    transitions: np.ndarray
    initial_dist: np.ndarray
    initial_state_idx: int
    num_states: int
    num_actions_p1: int
    num_actions_p2: int
    gamma: float
    horizon: int

    def sample_initial_state(self):
        """Sample from the original initial-state distribution."""

        return int(
            np.random.choice(
                self.num_states,
                p=self.initial_dist,
            )
        )


def build_game():
    """Construct the original 5x5 MAIL gridworld."""

    gamma = 0.9
    horizon = 16

    movements = [
        "left",
        "right",
        "up",
        "down",
    ]

    initial_state = [
        [3, 0],
        [4, 1],
    ]

    grid_game = GridZeroSum(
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
        gamma=gamma,
        starting_state=initial_state,
    )

    rewards, transitions, game_params = (
        convert_gridzero_to_markov_game(grid_game)
    )

    num_states = game_params["num_states"]

    initial_state_idx = (
        grid_game.all_states.index(initial_state)
    )

    initial_dist = np.zeros(
        num_states,
        dtype=np.float64,
    )

    initial_dist[initial_state_idx] = 1.0

    return GameSetup(
        grid_game=grid_game,
        rewards=rewards,
        transitions=transitions,
        initial_dist=initial_dist,
        initial_state_idx=initial_state_idx,
        num_states=num_states,
        num_actions_p1=game_params["num_actions_p1"],
        num_actions_p2=game_params["num_actions_p2"],
        gamma=gamma,
        horizon=horizon,
    )


def validate_policy(
    policy,
    num_states,
    num_actions,
):
    """Verify that a policy is a valid probability table."""

    policy = np.asarray(policy)

    expected_shape = (
        num_states,
        num_actions,
    )

    if policy.shape != expected_shape:
        raise ValueError(
            f"Expected policy shape {expected_shape}, "
            f"received {policy.shape}"
        )

    if not np.isfinite(policy).all():
        raise ValueError(
            "Policy contains non-finite probabilities"
        )

    if (policy < 0).any():
        raise ValueError(
            "Policy contains negative probabilities"
        )

    if not np.allclose(
        policy.sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Policy probabilities must sum to one"
        )


def compute_expert_policies(
    game,
    max_iterations=1000,
):
    """Compute both experts using the original MAIL solver."""

    solver = MarkovGameValueIteration(
        game.num_states,
        game.num_actions_p1,
        game.num_actions_p2,
        game.rewards,
        game.transitions,
        discount_factor=game.gamma,
    )

    _, mu_E, nu_E = solver.value_iteration(
        max_iterations=max_iterations
    )

    validate_policy(
        mu_E,
        game.num_states,
        game.num_actions_p1,
    )

    validate_policy(
        nu_E,
        game.num_states,
        game.num_actions_p2,
    )

    return mu_E, nu_E

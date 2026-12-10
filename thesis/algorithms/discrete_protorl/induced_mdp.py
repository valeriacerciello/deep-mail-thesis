
"""Single-agent interface to the original MAIL grid game."""

from dataclasses import dataclass

import numpy as np


@dataclass
class StepResult:
    observation: np.ndarray
    state_idx: int
    next_state_idx: int
    expert_action: int
    expert_reached_goal: bool
    horizon_reached: bool

    @property
    def done(self):
        return self.expert_reached_goal or self.horizon_reached


class InducedGridMDP:
    """Explore the grid game against a fixed expert policy."""

    def __init__(
        self,
        grid_game,
        transition_P,
        expert_policy,
        explorer_idx,
        initial_state_sampler,
        horizon,
    ):
        if explorer_idx not in (0, 1):
            raise ValueError("explorer_idx must be 0 or 1")

        if not isinstance(horizon, (int, np.integer)) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")

        self.grid_game = grid_game
        self.transition_P = transition_P
        self.expert_policy = expert_policy

        self.explorer_idx = explorer_idx
        self.expert_idx = 1 - explorer_idx

        self.initial_state_sampler = initial_state_sampler
        self.horizon = horizon

        self.num_states = len(grid_game.all_states)

        self.num_actions_p1 = len(
            grid_game.get_player_0().movements
        )
        self.num_actions_p2 = len(
            grid_game.get_player_1().movements
        )

        action_counts = (
            self.num_actions_p1,
            self.num_actions_p2,
        )

        self.num_actions = action_counts[self.explorer_idx]
        self.num_expert_actions = action_counts[self.expert_idx]

        expected_transition_shape = (
            self.num_states,
            self.num_actions_p1,
            self.num_actions_p2,
            self.num_states,
        )

        if transition_P.shape != expected_transition_shape:
            raise ValueError("Unexpected transition matrix shape")

        expected_expert_shape = (
            self.num_states,
            self.num_expert_actions,
        )

        if expert_policy.shape != expected_expert_shape:
            raise ValueError("Unexpected expert policy shape")

        self.state_idx = None
        self.episode_steps = 0
        self.episode_done = True

    def _observe(self, state_idx):
        """Return the original MAIL RGB observation."""
        observation = self.grid_game.render(state=state_idx)

        if observation is None:
            raise RuntimeError("The grid game must render RGB arrays")

        return observation

    def reset(self):
        """Start a new trajectory."""
        self.state_idx = int(self.initial_state_sampler())

        if not 0 <= self.state_idx < self.num_states:
            raise ValueError("Invalid initial state index")

        self.episode_steps = 0
        self.episode_done = False

        return self._observe(self.state_idx), self.state_idx

    def step(self, action):
        """Execute one explorer action against the fixed expert."""
        if self.episode_done:
            raise RuntimeError("Call reset() before step()")

        if not isinstance(action, (int, np.integer)):
            raise TypeError("Action must be an integer move ID")

        if not 0 <= action < self.num_actions:
            raise ValueError("Invalid explorer action")

        current_state = self.state_idx

        # Sample the fixed expert's action at the current state.
        expert_action = int(
            np.random.choice(
                self.num_expert_actions,
                p=self.expert_policy[current_state],
            )
        )

        # Preserve the original player ordering.
        if self.explorer_idx == 0:
            action_p1 = action
            action_p2 = expert_action
        else:
            action_p1 = expert_action
            action_p2 = action

        # Use the original MAIL transition mechanism.
        next_state = int(
            np.random.choice(
                self.num_states,
                p=self.transition_P[
                    current_state, action_p1, action_p2
                ],
            )
        )

        next_coordinates = self.grid_game.map_state_idx_to_state(
            next_state
        )

        expert_reached_goal = (
            next_coordinates[self.expert_idx]
            in self.grid_game.reward_coordinates
        )

        self.episode_steps += 1

        horizon_reached = self.episode_steps >= self.horizon

        self.state_idx = next_state
        self.episode_done = (
            expert_reached_goal or horizon_reached
        )

        observation = self._observe(next_state)

        return StepResult(
            observation=observation,
            state_idx=current_state,
            next_state_idx=next_state,
            expert_action=expert_action,
            expert_reached_goal=expert_reached_goal,
            horizon_reached=horizon_reached,
        )

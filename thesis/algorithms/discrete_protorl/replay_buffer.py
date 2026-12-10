
"""Replay buffer for task-agnostic discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/replay_buffer.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import numpy as np
import torch


class ReplayBuffer:
    """Circular replay buffer for discrete environment transitions."""

    def __init__(
        self,
        obs_shape,
        num_actions,
        capacity,
        device,
    ):

        if capacity <= 0:
            raise ValueError("Capacity must be positive")

        if num_actions <= 0:
            raise ValueError("Number of actions must be positive")

        self.obs_shape = tuple(obs_shape)
        self.num_actions = num_actions
        self.capacity = capacity
        self.device = torch.device(device)

        # Preserve the original ProtoRL observation dtype.
        self.obses = np.empty(
            (capacity, *obs_shape),
            dtype=np.uint8,
        )

        self.next_obses = np.empty(
            (capacity, *obs_shape),
            dtype=np.uint8,
        )

        # Discrete actions are integer indices.
        self.actions = np.empty(
            (capacity, 1),
            dtype=np.int64,
        )

        # Distinguish termination from horizon truncation.
        self.expert_reached_goals = np.empty(
            (capacity, 1),
            dtype=np.bool_,
        )

        self.horizon_reached = np.empty(
            (capacity, 1),
            dtype=np.bool_,
        )

        self.idx = 0
        self.full = False

    def __len__(self):

        return self.capacity if self.full else self.idx

    def _validate_observation(self, obs):

        if not isinstance(obs, np.ndarray):
            raise TypeError("Observation must be a NumPy array")

        if obs.shape != self.obs_shape:
            raise ValueError("Unexpected observation shape")

        if obs.dtype != np.uint8:
            raise TypeError("Observation must have dtype uint8")

    def add(
        self,
        obs,
        action,
        next_obs,
        expert_reached_goal,
        horizon_reached,
    ):
        """Store one environment transition."""

        self._validate_observation(obs)
        self._validate_observation(next_obs)

        if not isinstance(action, (int, np.integer)):
            raise TypeError("Action must be an integer")

        if not 0 <= action < self.num_actions:
            raise ValueError("Invalid discrete action")

        # Copy observations into the buffer.
        np.copyto(self.obses[self.idx], obs)

        np.copyto(self.next_obses[self.idx], next_obs)

        self.actions[self.idx, 0] = action

        self.expert_reached_goals[self.idx, 0] = (
            expert_reached_goal
        )

        self.horizon_reached[self.idx, 0] = (
            horizon_reached
        )

        # Circular replacement.
        self.idx = (self.idx + 1) % self.capacity

        self.full = self.full or self.idx == 0

    def sample(
        self,
        batch_size,
        discount,
        discount_mode="constant",
    ):
        """Sample a batch of transitions with replacement.

        Returns:
            obs: float32 tensor (B, C, H, W)
            actions: int64 tensor (B, 1)
            next_obs: float32 tensor (B, C, H, W)
            discounts: float32 tensor (B, 1)

        Observation values remain on the [0, 255] scale.
        Normalization is performed inside the encoder.
        """

        if len(self) == 0:
            raise ValueError("Cannot sample an empty replay buffer")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if not 0.0 <= discount <= 1.0:
            raise ValueError("Discount must be in [0, 1]")

        if discount_mode not in (
            "constant",
            "mask_goal",
            "mask_both",
        ):
            raise ValueError("Unknown discount mode")

        # Uniform sampling with replacement,
        # as in the original ProtoRL implementation.
        idxs = np.random.randint(
            0,
            len(self),
            size=batch_size,
        )

        obs = torch.as_tensor(
            self.obses[idxs],
            device=self.device,
        ).float()

        next_obs = torch.as_tensor(
            self.next_obses[idxs],
            device=self.device,
        ).float()

        actions = torch.as_tensor(
            self.actions[idxs],
            device=self.device,
        )

        discounts = np.full(
            (batch_size, 1),
            discount,
            dtype=np.float32,
        )

        if discount_mode == "mask_goal":

            discounts[
                self.expert_reached_goals[idxs]
            ] = 0.0

        elif discount_mode == "mask_both":

            terminal = (
                self.expert_reached_goals[idxs]
                | self.horizon_reached[idxs]
            )

            discounts[terminal] = 0.0

        discounts = torch.as_tensor(
            discounts,
            device=self.device,
        )

        return obs, actions, next_obs, discounts

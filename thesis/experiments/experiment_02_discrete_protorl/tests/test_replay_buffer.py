
"""Tests for the discrete ProtoRL replay buffer."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from thesis.algorithms.discrete_protorl.replay_buffer import (
    ReplayBuffer,
)

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
    preprocess_protorl,
)

from thesis.algorithms.discrete_protorl.encoder import Encoder


class TestReplayBuffer(unittest.TestCase):

    def setUp(self):

        self.buffer = ReplayBuffer(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            capacity=4,
            device="cpu",
        )

    def make_obs(self, value):

        return np.full(
            OBS_SHAPE,
            value,
            dtype=np.uint8,
        )

    def add_transition(
        self,
        value,
        action=0,
        goal=False,
        horizon=False,
    ):

        self.buffer.add(
            obs=self.make_obs(value),
            action=action,
            next_obs=self.make_obs(value + 1),
            expert_reached_goal=goal,
            horizon_reached=horizon,
        )

    def test_initialization(self):
        """Verify empty buffer and storage specifications."""

        self.assertEqual(len(self.buffer), 0)
        self.assertEqual(self.buffer.idx, 0)
        self.assertFalse(self.buffer.full)

        self.assertEqual(
            self.buffer.obses.shape,
            (4, *OBS_SHAPE),
        )

        self.assertEqual(
            self.buffer.obses.dtype,
            np.uint8,
        )

        self.assertEqual(
            self.buffer.actions.shape,
            (4, 1),
        )

        self.assertEqual(
            self.buffer.actions.dtype,
            np.int64,
        )

    def test_transition_storage(self):
        """Verify that a complete transition is stored correctly."""

        self.add_transition(
            value=100,
            action=2,
            goal=True,
            horizon=False,
        )

        self.assertEqual(len(self.buffer), 1)

        np.testing.assert_array_equal(
            self.buffer.obses[0],
            self.make_obs(100),
        )

        np.testing.assert_array_equal(
            self.buffer.next_obses[0],
            self.make_obs(101),
        )

        self.assertEqual(
            self.buffer.actions[0, 0],
            2,
        )

        self.assertTrue(
            self.buffer.expert_reached_goals[0, 0]
        )

        self.assertFalse(
            self.buffer.horizon_reached[0, 0]
        )

    def test_circular_replacement(self):
        """Verify capacity limits and overwriting."""

        for value in range(4):
            self.add_transition(value)

        self.assertEqual(len(self.buffer), 4)
        self.assertTrue(self.buffer.full)
        self.assertEqual(self.buffer.idx, 0)

        self.add_transition(10)
        self.add_transition(11)

        self.assertEqual(len(self.buffer), 4)
        self.assertEqual(self.buffer.idx, 2)

        expected_values = [10, 11, 2, 3]

        actual_values = (
            self.buffer.obses[:, 0, 0, 0]
        )

        np.testing.assert_array_equal(
            actual_values,
            expected_values,
        )

    def test_sample_specifications(self):
        """Verify sampled tensor shapes, dtypes and values."""

        self.add_transition(
            value=128,
            action=3,
        )

        obs, actions, next_obs, discounts = (
            self.buffer.sample(
                batch_size=8,
                discount=0.9,
            )
        )

        self.assertEqual(
            tuple(obs.shape),
            (8, *OBS_SHAPE),
        )

        self.assertEqual(
            tuple(next_obs.shape),
            (8, *OBS_SHAPE),
        )

        self.assertEqual(
            tuple(actions.shape),
            (8, 1),
        )

        self.assertEqual(
            tuple(discounts.shape),
            (8, 1),
        )

        self.assertEqual(obs.dtype, torch.float32)
        self.assertEqual(next_obs.dtype, torch.float32)
        self.assertEqual(actions.dtype, torch.int64)
        self.assertEqual(discounts.dtype, torch.float32)

        # Observations must not be normalized in the buffer.
        torch.testing.assert_close(
            obs,
            torch.full((8, *OBS_SHAPE), 128.0),
        )

        torch.testing.assert_close(
            next_obs,
            torch.full((8, *OBS_SHAPE), 129.0),
        )

        torch.testing.assert_close(
            actions,
            torch.full((8, 1), 3, dtype=torch.int64),
        )

    def test_discount_modes(self):
        """Verify all supported terminal discount conventions."""

        self.add_transition(10, goal=False, horizon=False)
        self.add_transition(20, goal=True, horizon=False)
        self.add_transition(30, goal=False, horizon=True)
        self.add_transition(40, goal=True, horizon=True)

        expected_discounts = {
            "constant": [0.9, 0.9, 0.9, 0.9],
            "mask_goal": [0.9, 0.0, 0.9, 0.0],
            "mask_both": [0.9, 0.0, 0.0, 0.0],
        }

        for mode, expected in expected_discounts.items():

            with self.subTest(mode=mode):

                # Sample each stored transition exactly once.
                with patch.object(
                    np.random,
                    "randint",
                    return_value=np.arange(4),
                ):

                    _, _, _, discounts = (
                        self.buffer.sample(
                            batch_size=4,
                            discount=0.9,
                            discount_mode=mode,
                        )
                    )

                torch.testing.assert_close(
                    discounts,
                    torch.tensor(expected).reshape(4, 1),
                )

    def test_observation_copy(self):
        """Verify that stored observations do not share input memory."""

        obs = self.make_obs(100)
        next_obs = self.make_obs(101)

        self.buffer.add(
            obs,
            0,
            next_obs,
            False,
            False,
        )

        # Modify the original arrays after insertion.
        obs.fill(0)
        next_obs.fill(0)

        np.testing.assert_array_equal(
            self.buffer.obses[0],
            self.make_obs(100),
        )

        np.testing.assert_array_equal(
            self.buffer.next_obses[0],
            self.make_obs(101),
        )

    def test_invalid_inputs(self):
        """Reject invalid sampling requests and transitions."""

        with self.assertRaises(ValueError):
            self.buffer.sample(4, 0.9)

        with self.assertRaises(ValueError):
            self.add_transition(100, action=4)

        with self.assertRaises(TypeError):
            self.add_transition(100, action=1.5)

        with self.assertRaises(TypeError):

            self.buffer.add(
                np.zeros(OBS_SHAPE, dtype=np.float32),
                0,
                self.make_obs(100),
                False,
                False,
            )

        self.assertEqual(len(self.buffer), 0)

        self.add_transition(100)

        with self.assertRaises(ValueError):
            self.buffer.sample(0, 0.9)

        with self.assertRaises(ValueError):
            self.buffer.sample(4, 1.5)

        with self.assertRaises(ValueError):
            self.buffer.sample(4, 0.9, "unknown")

    def test_encoder_compatibility(self):
        """Verify preprocessing, storage and encoder compatibility."""

        raw_obs = np.full(
            (64, 64, 3),
            128,
            dtype=np.uint8,
        )

        obs = preprocess_protorl(raw_obs)

        self.buffer.add(
            obs,
            1,
            obs,
            False,
            False,
        )

        sampled_obs, _, sampled_next_obs, _ = (
            self.buffer.sample(
                batch_size=4,
                discount=0.9,
            )
        )

        encoder = Encoder(
            obs_shape=OBS_SHAPE,
            proj_dim=16,
        )

        with torch.no_grad():

            h = encoder.encode(sampled_obs)

            next_z = encoder(sampled_next_obs)

        self.assertEqual(
            tuple(h.shape),
            (4, 2592),
        )

        self.assertEqual(
            tuple(next_z.shape),
            (4, 16),
        )

        self.assertTrue(torch.isfinite(h).all())
        self.assertTrue(torch.isfinite(next_z).all())


if __name__ == "__main__":
    unittest.main()

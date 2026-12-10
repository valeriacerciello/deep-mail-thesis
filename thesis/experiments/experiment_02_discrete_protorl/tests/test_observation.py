
"""Tests for Experiment 2 observation preprocessing."""

import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import torch
from torchvision import transforms

from environments.grid_world import GridZeroSum
from environments.player import Player

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
    preprocess_bc,
    preprocess_protorl,
)


class TestObservationPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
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

        state_idx = cls.grid_game.all_states.index(
            [[3, 0], [4, 1]]
        )

        cls.observation = cls.grid_game.render(state=state_idx)

    def test_bc_output(self):
        """Check the BC observation specification."""

        obs = preprocess_bc(self.observation)

        self.assertEqual(tuple(obs.shape), OBS_SHAPE)
        self.assertEqual(obs.dtype, torch.float32)
        self.assertTrue(obs.is_contiguous())

        # Allow floating-point rounding errors during resizing.
        tolerance = 1e-6

        self.assertGreaterEqual(obs.min().item(), -tolerance)
        self.assertLessEqual(obs.max().item(), 1.0 + tolerance)

    def test_protorl_output(self):
        """Check the ProtoRL observation specification."""

        obs = preprocess_protorl(self.observation)

        self.assertEqual(obs.shape, OBS_SHAPE)
        self.assertEqual(obs.dtype, np.uint8)
        self.assertTrue(obs.flags["C_CONTIGUOUS"])

        self.assertGreaterEqual(obs.min(), 0)
        self.assertLessEqual(obs.max(), 255)

    def test_original_mail_equivalence(self):
        """Compare against the original MAIL preprocessing."""

        img_array = self.observation.astype(np.float32) / 255.0

        expected = (
            torch.from_numpy(img_array)
            .permute(2, 0, 1)
            .to("cpu")
        )

        resize_transform = transforms.Resize(
            (32, 32),
            antialias=True,
        )

        expected = resize_transform(expected)

        actual = preprocess_bc(self.observation)

        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
        )

    def test_protorl_normalization_equivalence(self):
        """Check that the two normalized images agree
        up to uint8 quantization.
        """

        bc_obs = preprocess_bc(self.observation)

        protorl_obs = preprocess_protorl(self.observation)

        # Reproduce the normalization in ProtoRL's encoder.
        normalized_protorl_obs = (
            torch.from_numpy(protorl_obs).float() / 255.0
        )

        torch.testing.assert_close(
            normalized_protorl_obs,
            bc_obs,
            rtol=0,
            atol=0.5 / 255.0 + 1e-6,
        )

    def test_channel_order(self):
        """Check that RGB channels are not exchanged."""

        observation = np.zeros(
            (64, 64, 3),
            dtype=np.uint8,
        )

        observation[:, :, 0] = 255
        observation[:, :, 1] = 128
        observation[:, :, 2] = 0

        obs = preprocess_protorl(observation)

        np.testing.assert_array_equal(
            obs[0],
            np.full((32, 32), 255, dtype=np.uint8),
        )

        np.testing.assert_array_equal(
            obs[1],
            np.full((32, 32), 128, dtype=np.uint8),
        )

        np.testing.assert_array_equal(
            obs[2],
            np.zeros((32, 32), dtype=np.uint8),
        )

    def test_observation_not_modified(self):
        """Check that preprocessing preserves the raw input."""

        observation = self.observation.copy()
        original = observation.copy()

        preprocess_bc(observation)
        preprocess_protorl(observation)

        np.testing.assert_array_equal(
            observation,
            original,
        )

    def test_invalid_input(self):
        """Reject incorrectly formatted observations."""

        with self.assertRaises(ValueError):
            preprocess_bc(
                np.zeros((3, 32, 32), dtype=np.uint8)
            )

        with self.assertRaises(TypeError):
            preprocess_bc(
                np.zeros((32, 32, 3), dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()


"""Tests for the discrete ProtoRL encoder and initialization."""

import unittest

import numpy as np
import torch
import torch.nn as nn

from thesis.algorithms.discrete_protorl.encoder import Encoder
from thesis.algorithms.discrete_protorl.utils import weight_init

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
    preprocess_protorl,
)


class TestEncoder(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.batch_size = 4

        # Test-specific projection dimension.
        self.proj_dim = 16

        self.encoder = Encoder(
            obs_shape=OBS_SHAPE,
            proj_dim=self.proj_dim,
        )

        self.obs = torch.randint(
            low=0,
            high=256,
            size=(self.batch_size, *OBS_SHAPE),
        ).float()

    def test_representation_dimension(self):
        """Verify the convolutional representation dimension."""

        self.assertEqual(
            self.encoder.repr_dim,
            2592,
        )

        h = self.encoder.encode(self.obs)

        self.assertEqual(
            tuple(h.shape),
            (self.batch_size, 2592),
        )

        self.assertTrue(torch.isfinite(h).all())

    def test_projected_embedding(self):
        """Verify the projected embedding shape and values."""

        z = self.encoder(self.obs)

        self.assertEqual(
            tuple(z.shape),
            (self.batch_size, self.proj_dim),
        )

        h = self.encoder.encode(self.obs)
        expected = self.encoder.projector(h)

        torch.testing.assert_close(z, expected)

        self.assertTrue(torch.isfinite(z).all())

    def test_internal_normalization(self):
        """Verify that normalization takes place inside encode."""

        actual = self.encoder.encode(self.obs)

        expected = self.encoder.conv(
            self.obs / 255.0
        ).flatten(start_dim=1)

        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
        )

    def test_dynamic_representation_dimension(self):
        """Verify support for different observation sizes."""

        encoder = Encoder(
            obs_shape=(3, 40, 36),
            proj_dim=self.proj_dim,
        )

        # Expected spatial dimensions after four convolutions:
        # Height: 40 -> 19 -> 17 -> 15 -> 13
        # Width:  36 -> 17 -> 15 -> 13 -> 11

        expected_dim = 32 * 13 * 11

        self.assertEqual(
            encoder.repr_dim,
            expected_dim,
        )

        obs = torch.zeros(2, 3, 40, 36)

        h = encoder.encode(obs)

        self.assertEqual(
            tuple(h.shape),
            (2, expected_dim),
        )

    def test_gradient_flow(self):
        """Verify that representation learning can train the encoder."""

        self.encoder.zero_grad()

        z = self.encoder(self.obs)

        loss = z.square().mean()

        loss.backward()

        for name, parameter in self.encoder.named_parameters():

            with self.subTest(parameter=name):

                self.assertIsNotNone(parameter.grad)

                self.assertTrue(
                    torch.isfinite(parameter.grad).all()
                )

        self.assertGreater(
            self.encoder.conv[0].weight.grad.abs().sum().item(),
            0.0,
        )

        self.assertGreater(
            self.encoder.projector.weight.grad.abs().sum().item(),
            0.0,
        )

    def test_weight_initialization(self):
        """Verify orthogonal initialization and zero biases."""

        for module in self.encoder.modules():

            if not isinstance(module, (nn.Linear, nn.Conv2d)):
                continue

            with self.subTest(layer=module):

                weight = module.weight.detach().flatten(1)

                if isinstance(module, nn.Conv2d):
                    gain_squared = 2.0
                else:
                    gain_squared = 1.0

                rows, columns = weight.shape

                if rows <= columns:
                    gram = weight @ weight.T
                    dimension = rows
                else:
                    gram = weight.T @ weight
                    dimension = columns

                expected = gain_squared * torch.eye(dimension)

                torch.testing.assert_close(
                    gram,
                    expected,
                    rtol=1e-5,
                    atol=1e-5,
                )

                if module.bias is not None:

                    torch.testing.assert_close(
                        module.bias,
                        torch.zeros_like(module.bias),
                        rtol=0,
                        atol=0,
                    )

    def test_preprocessing_compatibility(self):
        """Verify compatibility with the ProtoRL observation pipeline."""

        raw_obs = np.full(
            (64, 64, 3),
            128,
            dtype=np.uint8,
        )

        processed_obs = preprocess_protorl(raw_obs)

        # Reproduce the conversion performed by the replay buffer.
        obs_tensor = (
            torch.from_numpy(processed_obs)
            .float()
            .unsqueeze(0)
        )

        h = self.encoder.encode(obs_tensor)
        z = self.encoder(obs_tensor)

        self.assertEqual(tuple(h.shape), (1, 2592))

        self.assertEqual(
            tuple(z.shape),
            (1, self.proj_dim),
        )

        self.assertTrue(torch.isfinite(h).all())
        self.assertTrue(torch.isfinite(z).all())


if __name__ == "__main__":
    unittest.main()

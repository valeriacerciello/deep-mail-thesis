
"""Tests for target-network updates and observation augmentation."""

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.augmentation as K

from thesis.algorithms.discrete_protorl.utils import (
    soft_update_params,
)

from thesis.algorithms.discrete_protorl.augmentation import (
    build_augmentation,
)

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
)


class TestSoftUpdate(unittest.TestCase):

    def setUp(self):

        self.online = nn.Linear(3, 2)
        self.target = nn.Linear(3, 2)

        with torch.no_grad():

            for parameter in self.online.parameters():
                parameter.fill_(10.0)

            for parameter in self.target.parameters():
                parameter.fill_(2.0)

    def test_soft_update(self):
        """Verify the analytical exponential moving average."""

        soft_update_params(
            self.online,
            self.target,
            tau=0.05,
        )

        expected = 0.05 * 10.0 + 0.95 * 2.0

        for parameter in self.target.parameters():

            torch.testing.assert_close(
                parameter,
                torch.full_like(parameter, expected),
            )

    def test_online_parameters_unchanged(self):
        """Verify that only target parameters are modified."""

        soft_update_params(
            self.online,
            self.target,
            tau=0.5,
        )

        for parameter in self.online.parameters():

            torch.testing.assert_close(
                parameter,
                torch.full_like(parameter, 10.0),
                rtol=0,
                atol=0,
            )

    def test_tau_boundaries(self):
        """Verify tau=0 and tau=1."""

        soft_update_params(
            self.online,
            self.target,
            tau=0.0,
        )

        for parameter in self.target.parameters():

            torch.testing.assert_close(
                parameter,
                torch.full_like(parameter, 2.0),
            )

        soft_update_params(
            self.online,
            self.target,
            tau=1.0,
        )

        for online, target in zip(
            self.online.parameters(),
            self.target.parameters(),
        ):

            torch.testing.assert_close(
                online,
                target,
                rtol=0,
                atol=0,
            )

    def test_no_gradients(self):
        """Verify that soft updates do not construct a graph."""

        soft_update_params(
            self.online,
            self.target,
            tau=0.05,
        )

        for network in (self.online, self.target):

            for parameter in network.parameters():

                self.assertIsNone(parameter.grad)
                self.assertIsNone(parameter.grad_fn)
                self.assertTrue(parameter.is_leaf)

    def test_invalid_tau(self):
        """Reject invalid moving-average coefficients."""

        for tau in (-0.1, 1.1):

            with self.subTest(tau=tau):

                with self.assertRaises(ValueError):

                    soft_update_params(
                        self.online,
                        self.target,
                        tau=tau,
                    )


class TestAugmentation(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.obs = torch.randint(
            0,
            256,
            (4, *OBS_SHAPE),
        ).float()

    def test_disabled_augmentation(self):
        """Zero padding must preserve observations exactly."""

        aug = build_augmentation(
            OBS_SHAPE,
            padding=0,
        )

        result = aug(self.obs)

        torch.testing.assert_close(
            result,
            self.obs,
            rtol=0,
            atol=0,
        )

    def test_output_specifications(self):
        """Preserve observation dimensions and pixel scale."""

        aug = build_augmentation(
            OBS_SHAPE,
            padding=2,
        )

        result = aug(self.obs)

        self.assertEqual(
            result.shape,
            self.obs.shape,
        )

        self.assertEqual(
            result.dtype,
            torch.float32,
        )

        self.assertTrue(
            torch.isfinite(result).all()
        )

        self.assertGreaterEqual(
            result.min().item(),
            -1e-4,
        )

        self.assertLessEqual(
            result.max().item(),
            255.0 + 1e-4,
        )

    def test_valid_random_crop(self):
        """Verify that each output is a valid padded-image crop."""

        padding = 2

        aug = build_augmentation(
            OBS_SHAPE,
            padding=padding,
        )

        result = aug(self.obs)

        padded = F.pad(
            self.obs,
            (padding, padding, padding, padding),
            mode="replicate",
        )

        _, height, width = OBS_SHAPE

        for i in range(self.obs.shape[0]):

            valid_crop = any(
                torch.allclose(
                    result[i],
                    padded[
                        i,
                        :,
                        y:y + height,
                        x:x + width,
                    ],
                    rtol=0,
                    atol=1e-4,
                )
                for y in range(2 * padding + 1)
                for x in range(2 * padding + 1)
            )

            self.assertTrue(valid_crop)

    def test_original_augmentation_equivalence(self):
        """Compare against the adapted original ProtoRL pipeline."""

        actual_aug = build_augmentation(
            OBS_SHAPE,
            padding=2,
        )

        reference_aug = nn.Sequential(
            nn.ReplicationPad2d(2),
            K.RandomCrop((32, 32)),
        )

        torch.manual_seed(123)
        actual = actual_aug(self.obs)

        torch.manual_seed(123)
        expected = reference_aug(self.obs)

        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
        )

    def test_input_preservation(self):
        """Augmentation must not modify the original observations."""

        original = self.obs.clone()

        aug = build_augmentation(
            OBS_SHAPE,
            padding=2,
        )

        aug(self.obs)

        torch.testing.assert_close(
            self.obs,
            original,
            rtol=0,
            atol=0,
        )

    def test_invalid_padding(self):
        """Reject invalid augmentation settings."""

        for padding in (-1, 1.5):

            with self.subTest(padding=padding):

                with self.assertRaises(ValueError):

                    build_augmentation(
                        OBS_SHAPE,
                        padding=padding,
                    )


if __name__ == "__main__":
    unittest.main()

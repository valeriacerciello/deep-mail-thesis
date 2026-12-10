
"""Tests for the discrete ProtoRL actor."""

import unittest

import torch
import torch.nn as nn
from torch.distributions import Categorical

from thesis.algorithms.discrete_protorl.actor import Actor
from thesis.algorithms.discrete_protorl.encoder import Encoder
from thesis.algorithms.discrete_protorl.utils import mlp


class TestActor(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.batch_size = 4
        self.repr_dim = 2592
        self.num_actions = 4

        # Smaller hidden dimensions for fast unit tests.
        self.actor = Actor(
            repr_dim=self.repr_dim,
            feature_dim=16,
            num_actions=self.num_actions,
            hidden_dim=32,
            hidden_depth=2,
        )

        self.h = torch.randn(
            self.batch_size,
            self.repr_dim,
        )

    def test_architecture(self):
        """Verify the architecture inherited from ProtoRL."""

        self.assertIsInstance(
            self.actor.pre_fc[0],
            nn.Linear,
        )

        self.assertIsInstance(
            self.actor.pre_fc[1],
            nn.LayerNorm,
        )

        linear_layers = [
            layer
            for layer in self.actor.fc
            if isinstance(layer, nn.Linear)
        ]

        self.assertEqual(len(linear_layers), 3)

        self.assertEqual(
            linear_layers[-1].out_features,
            self.num_actions,
        )

    def test_categorical_distribution(self):
        """Verify valid probabilities and log-probabilities."""

        dist = self.actor(self.h)

        self.assertIsInstance(dist, Categorical)

        self.assertEqual(
            tuple(dist.probs.shape),
            (self.batch_size, self.num_actions),
        )

        self.assertTrue(torch.isfinite(dist.probs).all())

        self.assertTrue(torch.isfinite(dist.logits).all())

        self.assertTrue((dist.probs >= 0).all())

        torch.testing.assert_close(
            dist.probs.sum(dim=-1),
            torch.ones(self.batch_size),
        )

        raw_logits = self.actor.fc(
            self.actor.pre_fc(self.h)
        )

        torch.testing.assert_close(
            dist.probs,
            torch.softmax(raw_logits, dim=-1),
        )

        torch.testing.assert_close(
            dist.logits,
            torch.log_softmax(raw_logits, dim=-1),
        )

    def test_action_sampling(self):
        """Verify valid discrete action IDs."""

        dist = self.actor(self.h)

        actions = dist.sample((100,))

        self.assertEqual(
            tuple(actions.shape),
            (100, self.batch_size),
        )

        self.assertEqual(actions.dtype, torch.int64)

        self.assertTrue((actions >= 0).all())

        self.assertTrue(
            (actions < self.num_actions).all()
        )

    def test_controlled_logits(self):
        """Verify probabilities and greedy action selection."""

        logits = torch.tensor(
            [0.0, 1.0, 3.0, -1.0]
        )

        with torch.no_grad():

            final_layer = self.actor.fc[-1]

            final_layer.weight.zero_()

            final_layer.bias.copy_(logits)

        dist = self.actor(self.h)

        expected = torch.softmax(
            logits,
            dim=-1,
        ).expand(self.batch_size, -1)

        torch.testing.assert_close(
            dist.probs,
            expected,
        )

        greedy_actions = dist.probs.argmax(dim=-1)

        torch.testing.assert_close(
            greedy_actions,
            torch.full(
                (self.batch_size,),
                2,
                dtype=torch.int64,
            ),
        )

    def test_gradient_flow(self):
        """Verify differentiability of the categorical policy."""

        self.actor.zero_grad()

        dist = self.actor(self.h)

        # Test objective, not the final SAC actor loss.
        action_costs = torch.tensor(
            [1.0, 2.0, 3.0, 4.0]
        )

        loss = (
            dist.probs * action_costs
        ).sum(dim=-1).mean()

        loss.backward()

        for name, parameter in self.actor.named_parameters():

            with self.subTest(parameter=name):

                self.assertIsNotNone(parameter.grad)

                self.assertTrue(
                    torch.isfinite(parameter.grad).all()
                )

        self.assertGreater(
            self.actor.fc[-1].weight.grad.abs().sum().item(),
            0.0,
        )

    def test_mlp_zero_hidden_depth(self):
        """Verify the original MLP helper's zero-depth case."""

        network = mlp(
            input_dim=16,
            hidden_dim=32,
            output_dim=4,
            hidden_depth=0,
        )

        self.assertEqual(len(network), 1)

        self.assertIsInstance(network[0], nn.Linear)

        output = network(torch.randn(2, 16))

        self.assertEqual(tuple(output.shape), (2, 4))

    def test_encoder_compatibility(self):
        """Verify that the actor receives encoder representations."""

        encoder = Encoder(
            obs_shape=(3, 32, 32),
            proj_dim=16,
        )

        obs = torch.randint(
            0,
            256,
            (self.batch_size, 3, 32, 32),
        ).float()

        with torch.no_grad():
            h = encoder.encode(obs)

        dist = self.actor(h)

        self.assertEqual(
            tuple(dist.probs.shape),
            (self.batch_size, self.num_actions),
        )

        self.assertTrue(torch.isfinite(dist.probs).all())


if __name__ == "__main__":
    unittest.main()

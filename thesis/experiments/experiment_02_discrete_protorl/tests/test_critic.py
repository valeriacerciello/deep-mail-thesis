
"""Tests for the discrete ProtoRL twin critics."""

import unittest

import torch
import torch.nn as nn

from thesis.algorithms.discrete_protorl.critic import Critic
from thesis.algorithms.discrete_protorl.actor import Actor
from thesis.algorithms.discrete_protorl.encoder import Encoder


class TestCritic(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.batch_size = 4
        self.repr_dim = 2592
        self.num_actions = 4

        # Smaller dimensions for fast unit tests.
        self.critic = Critic(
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
        """Verify the adapted twin critic architecture."""

        self.assertIsInstance(
            self.critic.pre_fc[0],
            nn.Linear,
        )

        self.assertIsInstance(
            self.critic.pre_fc[1],
            nn.LayerNorm,
        )

        for network in (
            self.critic.Q1,
            self.critic.Q2,
        ):

            linear_layers = [
                layer
                for layer in network
                if isinstance(layer, nn.Linear)
            ]

            self.assertEqual(len(linear_layers), 3)

            # No action concatenation.
            self.assertEqual(
                linear_layers[0].in_features,
                16,
            )

            # One output per action.
            self.assertEqual(
                linear_layers[-1].out_features,
                self.num_actions,
            )

    def test_output_shape(self):
        """Verify Q-values for all actions from both critics."""

        q1, q2 = self.critic(self.h)

        expected_shape = (
            self.batch_size,
            self.num_actions,
        )

        self.assertEqual(tuple(q1.shape), expected_shape)
        self.assertEqual(tuple(q2.shape), expected_shape)

        self.assertTrue(torch.isfinite(q1).all())
        self.assertTrue(torch.isfinite(q2).all())

    def test_separate_q_networks(self):
        """Verify that the two Q-networks have separate parameters."""

        q1_parameter_ids = {
            id(parameter)
            for parameter in self.critic.Q1.parameters()
        }

        q2_parameter_ids = {
            id(parameter)
            for parameter in self.critic.Q2.parameters()
        }

        self.assertTrue(
            q1_parameter_ids.isdisjoint(q2_parameter_ids)
        )

        # Changing Q1 must not change Q2.
        with torch.no_grad():

            _, q2_before = self.critic(self.h)

            self.critic.Q1[-1].bias.add_(1.0)

            _, q2_after = self.critic(self.h)

        torch.testing.assert_close(
            q2_before,
            q2_after,
            rtol=0,
            atol=0,
        )

    def test_action_value_selection(self):
        """Verify selection of the executed action's Q-value."""

        values_q1 = torch.tensor(
            [1.0, 2.0, 3.0, 4.0]
        )

        values_q2 = torch.tensor(
            [4.0, 3.0, 2.0, 1.0]
        )

        with torch.no_grad():

            self.critic.Q1[-1].weight.zero_()
            self.critic.Q1[-1].bias.copy_(values_q1)

            self.critic.Q2[-1].weight.zero_()
            self.critic.Q2[-1].bias.copy_(values_q2)

        q1, q2 = self.critic(self.h)

        actions = torch.tensor(
            [[0], [2], [1], [3]],
            dtype=torch.int64,
        )

        selected_q1 = q1.gather(1, actions)
        selected_q2 = q2.gather(1, actions)

        expected_q1 = torch.tensor(
            [[1.0], [3.0], [2.0], [4.0]]
        )

        expected_q2 = torch.tensor(
            [[4.0], [2.0], [3.0], [1.0]]
        )

        torch.testing.assert_close(
            selected_q1,
            expected_q1,
        )

        torch.testing.assert_close(
            selected_q2,
            expected_q2,
        )

        self.assertEqual(
            tuple(selected_q1.shape),
            (self.batch_size, 1),
        )

    def test_elementwise_minimum(self):
        """Verify the minimum across critics for each action."""

        with torch.no_grad():

            self.critic.Q1[-1].weight.zero_()

            self.critic.Q1[-1].bias.copy_(
                torch.tensor([1.0, 2.0, 3.0, 4.0])
            )

            self.critic.Q2[-1].weight.zero_()

            self.critic.Q2[-1].bias.copy_(
                torch.tensor([4.0, 3.0, 2.0, 1.0])
            )

        q1, q2 = self.critic(self.h)

        q_min = torch.min(q1, q2)

        expected = torch.tensor(
            [1.0, 2.0, 2.0, 1.0]
        ).expand(self.batch_size, -1)

        torch.testing.assert_close(
            q_min,
            expected,
        )

    def test_gradient_flow(self):
        """Verify gradient flow through both Q-networks."""

        self.critic.zero_grad()

        q1, q2 = self.critic(self.h)

        actions = torch.tensor(
            [[0], [1], [2], [3]],
            dtype=torch.int64,
        )

        selected_q1 = q1.gather(1, actions)
        selected_q2 = q2.gather(1, actions)

        # Artificial targets for testing gradient flow.
        target = torch.ones(self.batch_size, 1)

        loss = (
            (selected_q1 - target).square().mean()
            + (selected_q2 - target).square().mean()
        )

        loss.backward()

        for name, parameter in self.critic.named_parameters():

            with self.subTest(parameter=name):

                self.assertIsNotNone(parameter.grad)

                self.assertTrue(
                    torch.isfinite(parameter.grad).all()
                )

        for layer in (
            self.critic.pre_fc[0],
            self.critic.Q1[-1],
            self.critic.Q2[-1],
        ):

            self.assertGreater(
                layer.weight.grad.abs().sum().item(),
                0.0,
            )

    def test_encoder_actor_compatibility(self):
        """Verify compatibility of encoder, actor and critics."""

        encoder = Encoder(
            obs_shape=(3, 32, 32),
            proj_dim=16,
        )

        actor = Actor(
            repr_dim=encoder.repr_dim,
            feature_dim=16,
            num_actions=self.num_actions,
            hidden_dim=32,
            hidden_depth=2,
        )

        obs = torch.randint(
            0,
            256,
            (self.batch_size, 3, 32, 32),
        ).float()

        with torch.no_grad():

            h = encoder.encode(obs)

        dist = actor(h)

        q1, q2 = self.critic(h)

        self.assertEqual(
            q1.shape,
            dist.probs.shape,
        )

        self.assertEqual(
            q2.shape,
            dist.probs.shape,
        )

        q_min = torch.min(q1, q2)

        expected_q = (
            dist.probs * q_min
        ).sum(dim=-1, keepdim=True)

        self.assertEqual(
            tuple(expected_q.shape),
            (self.batch_size, 1),
        )

        self.assertTrue(
            torch.isfinite(expected_q).all()
        )


if __name__ == "__main__":
    unittest.main()

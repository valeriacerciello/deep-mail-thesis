
"""Tests for the exact discrete SAC learning objectives."""

import math
import unittest

import torch
from torch.distributions import Categorical

from thesis.algorithms.discrete_protorl.losses import (
    compute_soft_value,
    compute_critic_target,
    compute_critic_loss,
    compute_actor_loss,
    compute_temperature_loss,
)


class TestLosses(unittest.TestCase):

    def setUp(self):

        self.logits = torch.log(
            torch.tensor([
                [0.25, 0.25, 0.25, 0.25],
                [0.50, 0.25, 0.125, 0.125],
            ])
        ).requires_grad_()

        self.dist = Categorical(logits=self.logits)

        self.q1 = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
        ], requires_grad=True)

        self.q2 = torch.tensor([
            [4.0, 3.0, 2.0, 1.0],
            [3.0, 4.0, 1.0, 2.0],
        ], requires_grad=True)

        self.alpha = torch.tensor(
            0.2,
            requires_grad=True,
        )

    def expected_soft_values(self):
        """Manually calculated soft values."""

        # State 1:
        # Expected Q = 1.5
        # Entropy = log(4)

        # State 2:
        # Expected Q = 2.5
        # Entropy = 1.75 * log(2)

        return torch.tensor([
            [1.5 + 0.2 * math.log(4)],
            [2.5 + 0.2 * 1.75 * math.log(2)],
        ])

    def test_soft_value(self):
        """Compare exact soft values with analytical results."""

        actual = compute_soft_value(
            self.dist,
            self.q1,
            self.q2,
            self.alpha,
        )

        expected = self.expected_soft_values()

        self.assertEqual(tuple(actual.shape), (2, 1))

        torch.testing.assert_close(
            actual,
            expected,
        )

    def test_critic_target(self):
        """Verify Bellman targets and zero terminal discount."""

        reward = torch.tensor([
            [0.4],
            [0.7],
        ], requires_grad=True)

        discount = torch.tensor([
            [0.9],
            [0.0],
        ])

        target = compute_critic_target(
            reward=reward,
            discount=discount,
            next_dist=self.dist,
            target_q1=self.q1,
            target_q2=self.q2,
            alpha=self.alpha,
        )

        expected = torch.tensor([
            [0.4 + 0.9 * (1.5 + 0.2 * math.log(4))],
            [0.7],
        ])

        torch.testing.assert_close(
            target,
            expected,
        )

        self.assertEqual(tuple(target.shape), (2, 1))

        # The Bellman target must not have a gradient graph.
        self.assertFalse(target.requires_grad)
        self.assertIsNone(target.grad_fn)

    def test_critic_loss(self):
        """Verify the critic loss and gradients analytically."""

        q1 = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ], requires_grad=True)

        q2 = torch.tensor([
            [4.0, 3.0, 2.0, 1.0],
            [8.0, 7.0, 6.0, 5.0],
        ], requires_grad=True)

        actions = torch.tensor([
            [1],
            [3],
        ], dtype=torch.int64)

        targets = torch.tensor([
            [1.0],
            [6.0],
        ], requires_grad=True)

        loss = compute_critic_loss(
            q1,
            q2,
            actions,
            targets,
        )

        # Q1 selected: 2, 8
        # Q2 selected: 3, 5
        #
        # Loss = ((2-1)^2 + (8-6)^2) / 2
        #      + ((3-1)^2 + (5-6)^2) / 2
        #      = 5

        self.assertEqual(loss.ndim, 0)

        self.assertAlmostEqual(
            loss.item(),
            5.0,
            places=6,
        )

        loss.backward()

        expected_q1_grad = torch.tensor([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
        ])

        expected_q2_grad = torch.tensor([
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
        ])

        torch.testing.assert_close(
            q1.grad,
            expected_q1_grad,
        )

        torch.testing.assert_close(
            q2.grad,
            expected_q2_grad,
        )

        # No gradients through Bellman targets.
        self.assertIsNone(targets.grad)

    def test_actor_loss(self):
        """Compare the categorical actor loss with its exact value."""

        actual = compute_actor_loss(
            self.dist,
            self.q1,
            self.q2,
            self.alpha,
        )

        expected = -self.expected_soft_values().mean()

        self.assertEqual(actual.ndim, 0)

        torch.testing.assert_close(
            actual,
            expected,
        )

    def test_actor_gradient_flow(self):
        """Verify analytical actor gradients and gradient isolation."""

        loss = compute_actor_loss(
            self.dist,
            self.q1,
            self.q2,
            self.alpha,
        )

        loss.backward()

        with torch.no_grad():

            p = torch.softmax(self.logits, dim=1)

            log_p = torch.log_softmax(
                self.logits,
                dim=1,
            )

            q_min = torch.min(self.q1, self.q2)

            # Derivative of the per-state loss
            # with respect to each probability.
            g = (
                self.alpha * (log_p + 1.0)
                - q_min
            )

            # Apply the softmax Jacobian and batch mean.
            expected_grad = (
                p * (
                    g - (p * g).sum(
                        dim=1,
                        keepdim=True,
                    )
                )
            ) / p.shape[0]

        self.assertIsNotNone(self.logits.grad)

        self.assertTrue(
            torch.isfinite(self.logits.grad).all()
        )

        torch.testing.assert_close(
            self.logits.grad,
            expected_grad,
        )

        # Critic and temperature gradients must be absent.
        self.assertIsNone(self.q1.grad)
        self.assertIsNone(self.q2.grad)
        self.assertIsNone(self.alpha.grad)

    def test_temperature_loss(self):
        """Verify the temperature loss and its analytical gradient."""

        log_alpha = torch.tensor(
            math.log(0.2),
            requires_grad=True,
        )

        target_entropy = 1.0

        loss = compute_temperature_loss(
            self.dist,
            log_alpha,
            target_entropy,
        )

        mean_entropy = (
            math.log(4)
            + 1.75 * math.log(2)
        ) / 2.0

        expected = 0.2 * (
            mean_entropy - target_entropy
        )

        self.assertEqual(loss.ndim, 0)

        self.assertAlmostEqual(
            loss.item(),
            expected,
            places=6,
        )

        loss.backward()

        # dL / d(log_alpha) equals L for this objective.
        self.assertAlmostEqual(
            log_alpha.grad.item(),
            expected,
            places=6,
        )

        # The temperature loss must not update the actor.
        self.assertIsNone(self.logits.grad)

    def test_temperature_update_direction(self):
        """Verify that temperature moves in the correct direction."""

        cases = [
            (
                "high_entropy",
                [0.25, 0.25, 0.25, 0.25],
                "decrease",
            ),
            (
                "low_entropy",
                [0.97, 0.01, 0.01, 0.01],
                "increase",
            ),
        ]

        for name, probabilities, direction in cases:

            with self.subTest(case=name):

                dist = Categorical(
                    probs=torch.tensor([probabilities])
                )

                log_alpha = torch.tensor(
                    math.log(0.1),
                    requires_grad=True,
                )

                optimizer = torch.optim.SGD(
                    [log_alpha],
                    lr=0.1,
                )

                initial_alpha = log_alpha.exp().item()

                loss = compute_temperature_loss(
                    dist,
                    log_alpha,
                    target_entropy=1.0,
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                updated_alpha = log_alpha.exp().item()

                if direction == "increase":

                    self.assertGreater(
                        updated_alpha,
                        initial_alpha,
                    )

                else:

                    self.assertLess(
                        updated_alpha,
                        initial_alpha,
                    )

    def test_invalid_inputs(self):
        """Reject invalid tensor shapes and entropy targets."""

        with self.assertRaises(ValueError):

            compute_soft_value(
                self.dist,
                self.q1,
                torch.zeros(2, 3),
                self.alpha,
            )

        with self.assertRaises(ValueError):

            compute_soft_value(
                Categorical(logits=torch.zeros(2, 3)),
                self.q1,
                self.q2,
                self.alpha,
            )

        # A reward with shape (B,) could cause broadcasting.
        with self.assertRaises(ValueError):

            compute_critic_target(
                torch.zeros(2),
                torch.ones(2, 1),
                self.dist,
                self.q1,
                self.q2,
                self.alpha,
            )

        with self.assertRaises(ValueError):

            compute_critic_loss(
                self.q1,
                self.q2,
                torch.tensor([0, 1]),
                torch.zeros(2, 1),
            )

        with self.assertRaises(TypeError):

            compute_critic_loss(
                self.q1,
                self.q2,
                torch.zeros(2, 1),
                torch.zeros(2, 1),
            )

        with self.assertRaises(ValueError):

            compute_temperature_loss(
                self.dist,
                torch.tensor(math.log(0.1)),
                target_entropy=2.0,
            )


if __name__ == "__main__":
    unittest.main()

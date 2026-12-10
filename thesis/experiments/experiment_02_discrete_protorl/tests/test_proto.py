
"""Tests for prototype learning and intrinsic rewards."""

import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from thesis.algorithms.discrete_protorl.proto import Proto


class TestProto(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.proto = Proto(
            proj_dim=3,
            pred_dim=8,
            T=0.1,
            num_protos=4,
            num_iters=3,
            topk=3,
            queue_size=8,
        )

    def test_initialization(self):
        """Verify prototype, predictor and queue initialization."""

        self.assertEqual(
            tuple(self.proto.protos.weight.shape),
            (4, 3),
        )

        self.assertIsNone(self.proto.protos.bias)

        self.assertEqual(
            tuple(self.proto.queue.shape),
            (8, 3),
        )

        torch.testing.assert_close(
            self.proto.queue,
            torch.zeros(8, 3),
            rtol=0,
            atol=0,
        )

        self.assertEqual(self.proto.queue_ptr.item(), 0)

        buffers = dict(self.proto.named_buffers())

        self.assertIn("queue", buffers)
        self.assertIn("queue_ptr", buffers)

        self.assertEqual(self.proto.num_iters, 3)

    def test_sinkhorn_uniform_scores(self):
        """Equal scores must produce uniform assignments."""

        scores = torch.zeros(8, 4)

        assignments = self.proto.sinkhorn(scores)

        expected = torch.full((8, 4), 0.25)

        torch.testing.assert_close(
            assignments,
            expected,
        )

        self.assertFalse(assignments.requires_grad)

    def test_sinkhorn_balanced_assignments(self):
        """Verify probability normalization and balanced usage."""

        # More iterations to test convergence.
        self.proto.num_iters = 50

        scores = 0.1 * torch.randn(8, 4)

        assignments = self.proto.sinkhorn(scores)

        self.assertTrue(
            torch.isfinite(assignments).all()
        )

        self.assertTrue((assignments >= 0).all())

        # Assignments sum to one for each observation.
        torch.testing.assert_close(
            assignments.sum(dim=1),
            torch.ones(8),
        )

        # Total assignment mass per prototype is B / K.
        torch.testing.assert_close(
            assignments.sum(dim=0),
            torch.full((4,), 2.0),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_uniform_representation_loss(self):
        """Identical prototypes imply a loss of log(K)."""

        with torch.no_grad():

            self.proto.protos.weight.copy_(
                torch.tensor(
                    [[1.0, 0.0, 0.0]] * 4
                )
            )

        s = torch.randn(8, 3)
        t = torch.randn(8, 3)

        loss = self.proto(s, t)

        self.assertEqual(loss.ndim, 0)

        self.assertAlmostEqual(
            loss.item(),
            math.log(4),
            places=6,
        )

    def test_representation_gradient_flow(self):
        """Verify gradients through the online branch only."""

        s = torch.randn(
            8, 3, requires_grad=True
        )

        t = torch.randn(
            8, 3, requires_grad=True
        )

        loss = self.proto(s, t)

        self.assertTrue(torch.isfinite(loss))

        loss.backward()

        # Online embeddings receive gradients.
        self.assertIsNotNone(s.grad)

        self.assertTrue(torch.isfinite(s.grad).all())

        self.assertGreater(
            s.grad.abs().sum().item(),
            0.0,
        )

        # Target embeddings do not receive gradients.
        self.assertIsNone(t.grad)

        # Predictor and prototypes receive gradients.
        for name, parameter in self.proto.named_parameters():

            with self.subTest(parameter=name):

                self.assertIsNotNone(parameter.grad)

                self.assertTrue(
                    torch.isfinite(parameter.grad).all()
                )

        self.assertGreater(
            self.proto.protos.weight.grad.abs().sum().item(),
            0.0,
        )

        # Prototype weights were normalized before the loss.
        norms = self.proto.protos.weight.detach().norm(dim=1)

        torch.testing.assert_close(
            norms,
            torch.ones(4),
        )

    def test_reward_and_queue_wraparound(self):
        """Verify exact distances and circular queue replacement."""

        proto = Proto(
            proj_dim=2,
            pred_dim=4,
            T=0.1,
            num_protos=2,
            num_iters=3,
            topk=3,
            queue_size=4,
        )

        # A single candidate makes sampling deterministic.
        z1 = torch.tensor(
            [[1.0, 0.0]],
            requires_grad=True,
        )

        reward1 = proto.compute_reward(z1)

        expected_queue1 = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ])

        torch.testing.assert_close(
            proto.queue,
            expected_queue1,
        )

        # Sorted distances: 0, 0, 1, 1.
        torch.testing.assert_close(
            reward1,
            torch.tensor([[1.0]]),
        )

        self.assertFalse(reward1.requires_grad)

        self.assertFalse(proto.queue.requires_grad)

        self.assertEqual(proto.queue_ptr.item(), 2)

        # Second reward computation fills the queue.
        z2 = torch.tensor([[0.0, 1.0]])

        reward2 = proto.compute_reward(z2)

        expected_queue2 = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ])

        torch.testing.assert_close(
            proto.queue,
            expected_queue2,
        )

        # Sorted distances: 0, 0, sqrt(2), sqrt(2).
        torch.testing.assert_close(
            reward2,
            torch.tensor([[math.sqrt(2)]]),
        )

        self.assertEqual(proto.queue_ptr.item(), 0)

        # Third computation overwrites the first block.
        z3 = torch.tensor([[-1.0, 0.0]])

        proto.compute_reward(z3)

        expected_queue3 = torch.tensor([
            [-1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ])

        torch.testing.assert_close(
            proto.queue,
            expected_queue3,
        )

        self.assertEqual(proto.queue_ptr.item(), 2)

    def test_candidate_sampling(self):
        """Verify one categorical distribution per prototype."""

        proto = Proto(
            proj_dim=2,
            pred_dim=4,
            T=0.1,
            num_protos=2,
            num_iters=3,
            topk=1,
            queue_size=4,
        )

        with torch.no_grad():

            proto.protos.weight.copy_(torch.eye(2))

        z = torch.tensor([
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ])

        # Control which embedding each prototype samples.
        with patch.object(
            Categorical,
            "sample",
            autospec=True,
            return_value=torch.tensor([0, 1]),
        ) as mock_sample:

            reward = proto.compute_reward(z)

        distribution = mock_sample.call_args.args[0]

        expected_probs = F.softmax(
            torch.tensor([
                [1.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ]),
            dim=1,
        )

        torch.testing.assert_close(
            distribution.probs,
            expected_probs,
        )

        torch.testing.assert_close(
            proto.queue[:2],
            z[:2],
        )

        self.assertEqual(
            tuple(reward.shape),
            (3, 1),
        )

        self.assertTrue(torch.isfinite(reward).all())

    def test_invalid_configuration(self):
        """Reject invalid prototype and queue configurations."""

        valid_config = dict(
            proj_dim=3,
            pred_dim=8,
            T=0.1,
            num_protos=4,
            num_iters=3,
            topk=3,
            queue_size=8,
        )

        invalid_configs = [
            {"T": 0.0},
            {"num_protos": 0},
            {"num_iters": 0},
            {"queue_size": 7},
            {"topk": 0},
            {"topk": 9},
        ]

        for changes in invalid_configs:

            with self.subTest(changes=changes):

                config = {
                    **valid_config,
                    **changes,
                }

                with self.assertRaises(ValueError):
                    Proto(**config)


if __name__ == "__main__":
    unittest.main()


"""Prototype-based representation learning and intrinsic rewards.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .utils import weight_init


class Proto(nn.Module):
    """Learn prototypes and compute novelty-based intrinsic rewards."""

    def __init__(
        self,
        proj_dim,
        pred_dim,
        T,
        num_protos,
        num_iters,
        topk,
        queue_size,
    ):

        super().__init__()

        if T <= 0:
            raise ValueError("Temperature must be positive")

        if num_protos <= 0:
            raise ValueError("Number of prototypes must be positive")

        if num_iters <= 0:
            raise ValueError("Number of Sinkhorn iterations must be positive")

        if queue_size <= 0 or queue_size % num_protos != 0:
            raise ValueError(
                "Queue size must be a positive multiple of num_protos"
            )

        if not 1 <= topk <= queue_size:
            raise ValueError(
                "topk must be between 1 and queue_size"
            )

        # Preserve the original predictor architecture.
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim),
            nn.ReLU(),
            nn.Linear(pred_dim, proj_dim),
        )

        self.num_iters = num_iters
        self.T = T
        self.topk = topk
        self.num_protos = num_protos

        # Learnable prototypes.
        self.protos = nn.Linear(
            proj_dim,
            num_protos,
            bias=False,
        )

        # Candidate queue and circular pointer.
        self.register_buffer(
            "queue",
            torch.zeros(queue_size, proj_dim),
        )

        self.register_buffer(
            "queue_ptr",
            torch.zeros(1, dtype=torch.long),
        )

        self.apply(weight_init)

    @torch.no_grad()
    def _normalize_prototypes(self):
        """Normalize each prototype to unit L2 norm."""

        self.protos.weight.copy_(
            F.normalize(
                self.protos.weight,
                dim=1,
                p=2,
            )
        )

    def forward(self, s, t):
        """Compute the prototype-based representation loss.

        Inputs:
            s: online embeddings (B, proj_dim).
            t: target embeddings (B, proj_dim).

        Output:
            Scalar representation loss.
        """

        self._normalize_prototypes()

        # Online branch.
        s = self.predictor(s)
        s = F.normalize(s, dim=1, p=2)

        scores_s = self.protos(s)

        log_p_s = F.log_softmax(
            scores_s / self.T,
            dim=1,
        )

        # Target branch: no gradient propagation.
        with torch.no_grad():

            t = F.normalize(t, dim=1, p=2)

            scores_t = self.protos(t)

            q_t = self.sinkhorn(scores_t)

        # Cross-entropy between target assignments
        # and online prediction probabilities.
        loss = -(q_t * log_p_s).sum(dim=1).mean()

        return loss

    @torch.no_grad()
    def compute_reward(self, z):
        """Compute intrinsic rewards and update the candidate queue.

        Input:
            Next-state embeddings (B, proj_dim).

        Output:
            Intrinsic rewards (B, 1).
        """

        queue_size = self.queue.shape[0]

        self._normalize_prototypes()

        z = F.normalize(z, dim=1, p=2)

        # Each prototype defines a distribution over the batch.
        scores = self.protos(z).T

        probabilities = F.softmax(scores, dim=1)

        # Sample one candidate embedding per prototype.
        idx = Categorical(probs=probabilities).sample()

        # Insert the selected embeddings into the queue.
        ptr = int(self.queue_ptr[0])

        self.queue[ptr:ptr + self.num_protos] = z[idx]

        self.queue_ptr[0] = (
            ptr + self.num_protos
        ) % queue_size

        # Compute Euclidean distances to all queue entries.
        z_to_q = torch.norm(
            z[:, None, :] - self.queue[None, :, :],
            dim=2,
            p=2,
        )

        # Select the topk nearest neighbours.
        distances, _ = torch.topk(
            z_to_q,
            self.topk,
            dim=1,
            largest=False,
        )

        # Reward is the distance to the kth nearest neighbour.
        reward = distances[:, -1:]

        return reward

    @torch.no_grad()
    def sinkhorn(self, scores):
        """Compute approximately balanced prototype assignments.

        Input:
            Prototype similarities (B, num_protos).

        Output:
            Assignment probabilities (B, num_protos).
        """

        def remove_infs(x):

            maximum = x[torch.isfinite(x)].max().item()

            x[torch.isinf(x)] = maximum

            return x

        Q = scores / self.T

        Q -= Q.max()

        Q = torch.exp(Q).T

        Q = remove_infs(Q)

        Q /= Q.sum()

        # Desired row and column marginals.
        r = torch.ones(
            Q.shape[0],
            device=Q.device,
            dtype=Q.dtype,
        ) / Q.shape[0]

        c = torch.ones(
            Q.shape[1],
            device=Q.device,
            dtype=Q.dtype,
        ) / Q.shape[1]

        for _ in range(self.num_iters):

            u = Q.sum(dim=1)

            u = remove_infs(r / u)

            Q *= u.unsqueeze(dim=1)

            Q *= (
                c / Q.sum(dim=0)
            ).unsqueeze(dim=0)

        # Ensure that assignments sum to one per observation.
        Q = Q / Q.sum(dim=0, keepdim=True)

        return Q.T

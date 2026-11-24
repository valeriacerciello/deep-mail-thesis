
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. ProtoRL Encoder
# ============================================================

class ProtoEncoder(nn.Module):
    """
    ProtoRL-style encoder adapted to 32x32 gridworld images.

    Converts an RGB observation into a learned representation.
    """

    def __init__(
        self,
        image_size=32,
        in_channels=3,
        proj_dim=128
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, 32,
                kernel_size=3, stride=2
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 32,
                kernel_size=3, stride=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 32,
                kernel_size=3, stride=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 32,
                kernel_size=3, stride=1
            ),
            nn.ReLU(),
        )

        # Automatically determine the flattened feature size.
        with torch.no_grad():
            dummy = torch.zeros(
                1, in_channels, image_size, image_size
            )
            feature_dim = self.conv(dummy).flatten(1).shape[1]

        # Project CNN features into the representation space.
        self.projector = nn.Linear(feature_dim, proj_dim)

    def forward(self, obs):
        """
        Args:
            obs: Tensor of shape [B, 3, 32, 32],
                 already normalized to [0, 1].

        Returns:
            Representations of shape [B, proj_dim].
        """
        features = self.conv(obs)
        features = features.flatten(1)

        return self.projector(features)


# ============================================================
# 2. ProtoRL Prototype Model
# ============================================================

class ProtoModel(nn.Module):
    """
    Prototype-based self-supervised learning module.

    Learns representations by predicting the prototype
    assignments of next observations.

    Adapted from the original ProtoRL implementation:
    https://github.com/denisyarats/proto
    """

    def __init__(
        self,
        proj_dim=128,
        pred_dim=512,
        num_protos=512,
        temperature=0.1,
        sinkhorn_iters=3
    ):
        super().__init__()

        self.temperature = temperature
        self.sinkhorn_iters = sinkhorn_iters
        self.num_protos = num_protos

        # Predict the representation of the next observation.
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim),
            nn.ReLU(),
            nn.Linear(pred_dim, proj_dim)
        )

        # Learnable prototype vectors.
        self.prototypes = nn.Linear(
            proj_dim,
            num_protos,
            bias=False
        )

    @torch.no_grad()
    def sinkhorn(self, scores):
        """
        Compute approximately balanced prototype assignments.

        Args:
            scores: Tensor of shape [B, num_protos].

        Returns:
            Assignment probabilities of shape [B, num_protos].
        """

        Q = (scores / self.temperature).T

        # Numerically stable exponentiation.
        Q = torch.exp(Q - Q.max())
        Q = Q / Q.sum().clamp_min(1e-12)

        num_protos, batch_size = Q.shape

        for _ in range(self.sinkhorn_iters):

            # Normalize rows.
            Q = Q / Q.sum(
                dim=1, keepdim=True
            ).clamp_min(1e-12)

            Q = Q / num_protos

            # Normalize columns.
            Q = Q / Q.sum(
                dim=0, keepdim=True
            ).clamp_min(1e-12)

            Q = Q / batch_size

        # Columns should sum to approximately one.
        return (Q * batch_size).T

    def forward(self, z, next_z):
        """
        Compute the self-supervised prototype prediction loss.

        Args:
            z: Current observation representations [B, proj_dim].
            next_z: Target representations of next observations
                    [B, proj_dim].

        Returns:
            Scalar prototype prediction loss.
        """

        # Normalize the learned prototypes.
        weights = F.normalize(
            self.prototypes.weight,
            dim=1
        )

        # Predict the next observation representation.
        predicted = self.predictor(z)
        predicted = F.normalize(predicted, dim=1)

        # Target representations are not backpropagated through.
        target = F.normalize(
            next_z.detach(),
            dim=1
        )

        # Scores of predicted representations against prototypes.
        predicted_scores = F.linear(
            predicted,
            weights
        )

        # Compute balanced target prototype assignments.
        with torch.no_grad():
            target_scores = F.linear(
                target,
                weights
            )

            assignments = self.sinkhorn(target_scores)

        # Predicted prototype probabilities.
        log_probs = F.log_softmax(
            predicted_scores / self.temperature,
            dim=1
        )

        # Self-supervised prototype prediction loss.
        loss = -(
            assignments * log_probs
        ).sum(dim=1).mean()

        return loss


# ============================================================
# 3. ProtoRL Novelty Reward
# ============================================================

class ProtoNoveltyQueue(nn.Module):
    """
    Prototype-guided candidate queue and k-NN novelty reward.

    Adapted from ProtoRL. Novelty is computed against
    previously stored representations before updating
    the queue with the current batch.
    """

    def __init__(
        self,
        proj_dim=128,
        queue_size=2048,
        topk=3
    ):
        super().__init__()

        assert queue_size > 0
        assert 1 <= topk <= queue_size

        self.queue_size = queue_size
        self.topk = topk

        self.register_buffer(
            "queue",
            torch.zeros(queue_size, proj_dim)
        )

        self.register_buffer(
            "queue_ptr",
            torch.zeros(1, dtype=torch.long)
        )

        self.register_buffer(
            "queue_filled",
            torch.zeros(1, dtype=torch.long)
        )

    @torch.no_grad()
    def compute_reward(self, z, proto_model):
        """
        Compute novelty for a batch of representations
        and update the prototype-guided candidate queue.

        Args:
            z: Representations [B, proj_dim].
            proto_model: Trained or partially trained
                         ProtoModel instance.

        Returns:
            Intrinsic rewards [B, 1].
        """

        z = F.normalize(z.detach(), dim=1)

        # --------------------------------------------
        # 1. Compute novelty against the existing queue
        # --------------------------------------------

        filled = int(self.queue_filled.item())

        if filled >= self.topk:
            stored = self.queue[:filled]

            distances = torch.cdist(z, stored, p=2)

            nearest_distances = torch.topk(
                distances,
                k=self.topk,
                dim=1,
                largest=False
            ).values

            reward = nearest_distances[:, -1:]

        else:
            # Not enough stored representations yet.
            reward = torch.zeros(
                z.shape[0], 1,
                device=z.device,
                dtype=z.dtype
            )

        # --------------------------------------------
        # 2. Select candidates using learned prototypes
        # --------------------------------------------

        weights = F.normalize(
            proto_model.prototypes.weight,
            dim=1
        )

        scores = F.linear(z, weights)

        # Each prototype samples one representation
        # from the current batch.
        probabilities = F.softmax(scores.T, dim=1)

        
        # Each prototype selects a candidate observation.
        indices = torch.multinomial(
            probabilities,
            num_samples=1
        ).squeeze(1)

        # Keep each selected batch element only once.
        unique_indices = torch.unique(indices)
        selected = z[unique_indices]

        # --------------------------------------------
        # 3. Update the circular candidate queue
        # --------------------------------------------

        num_selected = selected.shape[0]
        ptr = int(self.queue_ptr.item())

        # Handle circular wrapping, even when the number
        # of selected candidates varies between updates.
        positions = (
            ptr + torch.arange(
                num_selected,
                device=z.device
            )
        ) % self.queue_size

        self.queue[positions] = selected

        # Update queue pointer.
        new_ptr = (
            ptr + num_selected
        ) % self.queue_size

        self.queue_ptr.fill_(new_ptr)

        # Track how many queue positions contain data.
        new_filled = min(
            self.queue_size,
            filled + num_selected
        )

        self.queue_filled.fill_(new_filled)


        return reward

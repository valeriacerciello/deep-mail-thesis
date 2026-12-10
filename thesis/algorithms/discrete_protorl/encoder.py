
"""Convolutional encoder for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch
import torch.nn as nn

from .utils import weight_init


class Encoder(nn.Module):
    """Encode pixel observations and project their representations."""

    def __init__(self, obs_shape, proj_dim):

        super().__init__()

        if len(obs_shape) != 3:
            raise ValueError(
                "Expected observation shape (C, H, W)"
            )

        self.obs_shape = tuple(obs_shape)
        self.proj_dim = proj_dim

        # Preserve the original ProtoRL convolutional architecture.
        self.conv = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 3, stride=2),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
        )

        # Infer the representation dimension from the input shape.
        with torch.no_grad():

            dummy_obs = torch.zeros(
                1, *self.obs_shape
            )

            dummy_features = self.conv(dummy_obs)

            self.repr_dim = dummy_features.flatten(1).shape[1]

        # Preserve the original linear projection head.
        self.projector = nn.Linear(
            self.repr_dim,
            proj_dim,
        )

        self.apply(weight_init)

    def encode(self, obs):
        """Return the convolutional representation h.

        Input:
            Batched observations (B, C, H, W)
            with pixel values in [0, 255].

        Output:
            Representations (B, repr_dim).
        """

        obs = obs / 255.0

        h = self.conv(obs)

        h = h.flatten(start_dim=1)

        return h

    def forward(self, obs):
        """Return the projected embedding z.

        Output:
            Embeddings (B, proj_dim).
        """

        h = self.encode(obs)

        z = self.projector(h)

        return z

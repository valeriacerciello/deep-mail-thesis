
"""Categorical actor for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch.nn as nn
from torch.distributions import Categorical

from .utils import mlp, weight_init


class Actor(nn.Module):
    """Categorical policy over discrete actions."""

    def __init__(
        self,
        repr_dim,
        feature_dim,
        num_actions,
        hidden_dim,
        hidden_depth,
    ):

        super().__init__()

        if num_actions < 2:
            raise ValueError(
                "Expected at least two discrete actions"
            )

        self.num_actions = num_actions

        # Preserve the original feature transformation.
        self.pre_fc = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )

        # Output one logit per discrete action.
        self.fc = mlp(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=num_actions,
            hidden_depth=hidden_depth,
        )

        # Preserve original ProtoRL initialization.
        self.apply(weight_init)

    def forward(self, obs):
        """Return a categorical action distribution.

        Input:
            Encoder representations (B, repr_dim).

        Output:
            Categorical distribution over num_actions.
        """

        h = self.pre_fc(obs)

        logits = self.fc(h)

        dist = Categorical(logits=logits)

        return dist

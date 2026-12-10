
"""Twin Q-networks for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch.nn as nn

from .utils import mlp, weight_init


class Critic(nn.Module):
    """Twin critics that estimate Q-values for all discrete actions."""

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

        # Preserve the original shared feature transformation.
        self.pre_fc = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )

        # Each Q-network outputs one value per discrete action.
        self.Q1 = mlp(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=num_actions,
            hidden_depth=hidden_depth,
        )

        self.Q2 = mlp(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=num_actions,
            hidden_depth=hidden_depth,
        )

        # Preserve original ProtoRL initialization.
        self.apply(weight_init)

    def forward(self, obs):
        """Return Q-values for all discrete actions.

        Input:
            Encoder representations (B, repr_dim).

        Output:
            Two tensors of shape (B, num_actions).
        """

        h = self.pre_fc(obs)

        q1 = self.Q1(h)
        q2 = self.Q2(h)

        return q1, q2

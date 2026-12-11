
"""Shared utilities for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/utils.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch.nn as nn
import torch


def weight_init(module):
    """Initialize linear and convolutional layers as in ProtoRL."""

    if isinstance(module, nn.Linear):

        nn.init.orthogonal_(module.weight)

        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(
        module,
        (nn.Conv2d, nn.ConvTranspose2d),
    ):

        gain = nn.init.calculate_gain("relu")

        nn.init.orthogonal_(module.weight, gain=gain)

        if module.bias is not None:
            nn.init.zeros_(module.bias)


def mlp(
    input_dim,
    hidden_dim,
    output_dim,
    hidden_depth,
    output_mod=None,
    use_ln=False,
):
    """Construct an MLP following the original ProtoRL architecture."""

    if hidden_depth == 0:

        layers = [
            nn.Linear(input_dim, output_dim)
        ]

    else:

        layers = [
            nn.Linear(input_dim, hidden_dim)
        ]

        if use_ln:
            layers += [
                nn.LayerNorm(hidden_dim),
                nn.Tanh(),
            ]

        else:
            layers += [
                nn.ReLU(inplace=True)
            ]

        for _ in range(hidden_depth - 1):

            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            ]

        layers.append(
            nn.Linear(hidden_dim, output_dim)
        )

    if output_mod is not None:
        layers.append(output_mod)

    return nn.Sequential(*layers)


@torch.no_grad()
def soft_update_params(net, target_net, tau):
    """Update target parameters using exponential moving averaging."""

    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be in [0, 1]")

    for param, target_param in zip(
        net.parameters(),
        target_net.parameters(),
    ):

        target_param.copy_(
            tau * param + (1.0 - tau) * target_param
        )


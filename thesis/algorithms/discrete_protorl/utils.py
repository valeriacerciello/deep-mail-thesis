
"""Shared utilities for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/utils.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch.nn as nn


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

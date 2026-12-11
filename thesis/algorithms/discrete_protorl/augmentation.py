
"""Random-shift observation augmentation for discrete ProtoRL.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import torch.nn as nn
import kornia.augmentation as K


def build_augmentation(obs_shape, padding):
    """Construct replication-padding and random-crop augmentation.

    Input and output:
        Batched observations (B, C, H, W).

    Padding of zero disables augmentation.
    """

    if len(obs_shape) != 3:
        raise ValueError(
            "Expected observation shape (C, H, W)"
        )

    if not isinstance(padding, int) or padding < 0:
        raise ValueError(
            "Padding must be a non-negative integer"
        )

    _, height, width = obs_shape

    if padding == 0:
        return nn.Identity()

    return nn.Sequential(
        nn.ReplicationPad2d(padding),
        K.RandomCrop((height, width)),
    )


"""Observation preprocessing for discrete ProtoRL and MAIL behaviour cloning."""

import numpy as np
import torch
from torchvision import transforms


IMAGE_SIZE = 32
OBS_SHAPE = (3, IMAGE_SIZE, IMAGE_SIZE)


def preprocess_bc(observation, device="cpu"):
    """Reproduce the original MAIL observation preprocessing.

    Input:
        NumPy array with shape (H, W, 3), dtype uint8.

    Output:
        PyTorch tensor with shape (3, 32, 32),
        dtype float32 and pixel values in [0, 1].
    """

    if not isinstance(observation, np.ndarray):
        raise TypeError("Observation must be a NumPy array")

    if observation.ndim != 3 or observation.shape[-1] != 3:
        raise ValueError("Expected an RGB observation in HWC format")

    if observation.dtype != np.uint8:
        raise TypeError("Expected observation dtype uint8")

    # Normalize exactly as in the original MAIL implementation.
    img_array = observation.astype(np.float32) / 255.0

    # Convert from HWC to CHW.
    state_tensor = torch.from_numpy(img_array)
    state_tensor = state_tensor.permute(2, 0, 1).to(device)

    # Preserve the original MAIL resizing convention.
    resize_transform = transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        antialias=True,
    )

    state_tensor = resize_transform(state_tensor)

    return state_tensor.contiguous()


def preprocess_protorl(observation):
    """Prepare an observation for the ProtoRL replay buffer.

    Input:
        NumPy array with shape (H, W, 3), dtype uint8.

    Output:
        NumPy array with shape (3, 32, 32),
        dtype uint8 and pixel values in [0, 255].
    """

    # Share the original MAIL spatial preprocessing.
    state_tensor = preprocess_bc(observation)

    # Restore the original ProtoRL pixel scale.
    state_tensor = (
        (state_tensor * 255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )

    return state_tensor.contiguous().numpy()

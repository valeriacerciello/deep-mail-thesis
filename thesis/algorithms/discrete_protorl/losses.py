
"""Exact discrete SAC objectives for task-agnostic ProtoRL.

Adapted from the continuous SAC updates in:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import math

import torch
import torch.nn.functional as F


def _check_column(tensor, batch_size, name):
    """Validate the shape of a batched scalar quantity."""

    if tensor.shape != (batch_size, 1):
        raise ValueError(
            f"{name} must have shape ({batch_size}, 1)"
        )


def _check_q_values(q1, q2):
    """Validate the shapes of the twin Q-value tensors."""

    if q1.ndim != 2 or q1.shape != q2.shape:
        raise ValueError(
            "Q-values must have matching shapes (B, num_actions)"
        )


def _check_scalar(tensor, name):
    """Validate scalar parameters."""

    if tensor.ndim != 0:
        raise ValueError(f"{name} must be a scalar tensor")


def compute_soft_value(dist, q1, q2, alpha):
    """Compute the exact expected soft value.

    Inputs:
        dist: categorical policy distribution.
        q1, q2: Q-value tensors (B, num_actions).
        alpha: scalar temperature tensor.

    Output:
        Soft state values (B, 1).
    """

    _check_q_values(q1, q2)
    _check_scalar(alpha, "alpha")

    probabilities = dist.probs

    if probabilities.shape != q1.shape:
        raise ValueError(
            "Policy probabilities and Q-values must match"
        )

    q_min = torch.min(q1, q2)

    expected_q = (
        probabilities * q_min
    ).sum(dim=1, keepdim=True)

    entropy = dist.entropy().unsqueeze(-1)

    soft_value = expected_q + alpha * entropy

    return soft_value


@torch.no_grad()
def compute_critic_target(
    reward,
    discount,
    next_dist,
    target_q1,
    target_q2,
    alpha,
):
    """Compute the discrete soft Bellman target."""

    _check_q_values(target_q1, target_q2)

    batch_size = target_q1.shape[0]

    _check_column(reward, batch_size, "reward")
    _check_column(discount, batch_size, "discount")

    target_v = compute_soft_value(
        next_dist,
        target_q1,
        target_q2,
        alpha,
    )

    target_q = reward + discount * target_v

    return target_q


def compute_critic_loss(q1, q2, action, target_q):
    """Compute the sum of the two critic MSE losses."""

    _check_q_values(q1, q2)

    batch_size = q1.shape[0]

    _check_column(action, batch_size, "action")
    _check_column(target_q, batch_size, "target_q")

    if action.dtype != torch.int64:
        raise TypeError(
            "Actions must have dtype torch.int64"
        )

    # Select Q-values corresponding to executed actions.
    q1_selected = q1.gather(dim=1, index=action)
    q2_selected = q2.gather(dim=1, index=action)

    target_q = target_q.detach()

    critic_loss = (
        F.mse_loss(q1_selected, target_q)
        + F.mse_loss(q2_selected, target_q)
    )

    return critic_loss


def compute_actor_loss(dist, q1, q2, alpha):
    """Compute the exact categorical actor objective."""

    # Prevent gradients through the critics and temperature.
    soft_value = compute_soft_value(
        dist,
        q1.detach(),
        q2.detach(),
        alpha.detach(),
    )

    actor_loss = -soft_value.mean()

    return actor_loss


def compute_temperature_loss(
    dist,
    log_alpha,
    target_entropy,
):
    """Compute the entropy-based temperature objective."""

    _check_scalar(log_alpha, "log_alpha")

    max_entropy = math.log(dist.probs.shape[-1])

    if not 0.0 <= target_entropy <= max_entropy:
        raise ValueError(
            "Target entropy must be between zero "
            "and log(num_actions)"
        )

    alpha = log_alpha.exp()

    # Prevent gradients through the actor.
    entropy = dist.entropy().detach()

    alpha_loss = (
        alpha * (entropy - target_entropy)
    ).mean()

    return alpha_loss

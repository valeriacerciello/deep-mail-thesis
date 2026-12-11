
"""Task-agnostic discrete ProtoRL exploration agent.

Adapted from the original ProtoRL implementation:
https://github.com/denisyarats/proto/blob/e9899b4/proto.py

Copyright (c) 2021 Denis Yarats.
Distributed under the MIT License (see LICENSE).
"""

import math
from itertools import chain

import numpy as np
import torch

from .encoder import Encoder
from .actor import Actor
from .critic import Critic
from .proto import Proto
from .augmentation import build_augmentation
from .utils import soft_update_params

from .losses import (
    compute_critic_target,
    compute_critic_loss,
    compute_actor_loss,
    compute_temperature_loss,
)


class ProtoAgent:
    """Task-agnostic ProtoRL agent for discrete action spaces."""

    def __init__(
        self,
        *,
        obs_shape,
        num_actions,
        device,
        batch_size,
        num_seed_steps,
        discount,
        discount_mode,
        augmentation_padding,
        target_entropy,
        proj_dim=128,
        pred_dim=512,
        feature_dim=50,
        hidden_dim=1024,
        hidden_depth=2,
        T=0.1,
        num_protos=512,
        num_iters=3,
        topk=3,
        queue_size=2048,
        init_temperature=0.1,
        lr=1e-4,
        actor_update_frequency=2,
        critic_target_tau=0.01,
        critic_target_update_frequency=2,
        encoder_target_tau=0.05,
        encoder_update_frequency=2,
    ):

        # Validate agent configuration.
        positive_integers = {
            "batch_size": batch_size,
            "num_seed_steps": num_seed_steps,
            "actor_update_frequency": actor_update_frequency,
            "critic_target_update_frequency":
                critic_target_update_frequency,
            "encoder_update_frequency":
                encoder_update_frequency,
        }

        for name, value in positive_integers.items():

            if not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if num_actions < 2:
            raise ValueError(
                "Expected at least two discrete actions"
            )

        if not 0.0 <= discount <= 1.0:
            raise ValueError("Discount must be in [0, 1]")

        if discount_mode not in (
            "constant",
            "mask_goal",
            "mask_both",
        ):
            raise ValueError("Unknown discount mode")

        if not 0.0 <= target_entropy <= math.log(num_actions):
            raise ValueError("Invalid categorical target entropy")

        if not math.isfinite(init_temperature) or init_temperature <= 0:
            raise ValueError("Initial temperature must be positive")

        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be positive")

        for tau in (critic_target_tau, encoder_target_tau):

            if not 0.0 <= tau <= 1.0:
                raise ValueError("Target tau must be in [0, 1]")

        # Training configuration.
        self.obs_shape = tuple(obs_shape)
        self.num_actions = num_actions
        self.device = torch.device(device)

        self.batch_size = batch_size
        self.num_seed_steps = num_seed_steps

        self.discount = discount
        self.discount_mode = discount_mode

        self.target_entropy = target_entropy
        self.lr = lr

        self.actor_update_frequency = actor_update_frequency

        self.critic_target_tau = critic_target_tau

        self.critic_target_update_frequency = (
            critic_target_update_frequency
        )

        self.encoder_target_tau = encoder_target_tau

        self.encoder_update_frequency = (
            encoder_update_frequency
        )

        # Online and target encoders.
        self.encoder = Encoder(
            obs_shape=obs_shape,
            proj_dim=proj_dim,
        ).to(self.device)

        self.encoder_target = Encoder(
            obs_shape=obs_shape,
            proj_dim=proj_dim,
        ).to(self.device)

        self.encoder_target.load_state_dict(
            self.encoder.state_dict()
        )

        self.encoder_target.requires_grad_(False)

        repr_dim = self.encoder.repr_dim

        # Categorical actor.
        self.actor = Actor(
            repr_dim=repr_dim,
            feature_dim=feature_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            hidden_depth=hidden_depth,
        ).to(self.device)

        # Online and target critics.
        self.critic = Critic(
            repr_dim=repr_dim,
            feature_dim=feature_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            hidden_depth=hidden_depth,
        ).to(self.device)

        self.critic_target = Critic(
            repr_dim=repr_dim,
            feature_dim=feature_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            hidden_depth=hidden_depth,
        ).to(self.device)

        self.critic_target.load_state_dict(
            self.critic.state_dict()
        )

        self.critic_target.requires_grad_(False)

        # Prototype-based representation learning.
        self.proto = Proto(
            proj_dim=proj_dim,
            pred_dim=pred_dim,
            T=T,
            num_protos=num_protos,
            num_iters=num_iters,
            topk=topk,
            queue_size=queue_size,
        ).to(self.device)

        # Learnable log-temperature.
        self.log_alpha = torch.tensor(
            math.log(init_temperature),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        # Observation augmentation.
        self.aug = build_augmentation(
            obs_shape=obs_shape,
            padding=augmentation_padding,
        ).to(self.device)

        self.init_optimizers(lr)

        self.train()

        # Preserve the original target-network modes.
        self.encoder_target.train()
        self.critic_target.train()

    def init_optimizers(self, lr):
        """Initialize the four original ProtoRL optimizers."""

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=lr,
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=lr,
        )

        self.proto_optimizer = torch.optim.Adam(
            chain(
                self.encoder.parameters(),
                self.proto.parameters(),
            ),
            lr=lr,
        )

        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha],
            lr=lr,
        )

    def train(self, training=True):
        """Set the training mode of the online networks."""

        self.training = training

        self.actor.train(training)
        self.critic.train(training)
        self.encoder.train(training)
        self.proto.train(training)

    @property
    def alpha(self):
        """Return the positive entropy temperature."""

        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, sample=False):
        """Select a discrete action from a preprocessed observation.

        Input:
            NumPy uint8 observation (C, H, W).

        Output:
            Python integer action ID.
        """

        if not isinstance(obs, np.ndarray):
            raise TypeError("Observation must be a NumPy array")

        if obs.shape != self.obs_shape:
            raise ValueError("Unexpected observation shape")

        if obs.dtype != np.uint8:
            raise TypeError("Observation must have dtype uint8")

        obs = torch.as_tensor(
            obs,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        h = self.encoder.encode(obs)

        dist = self.actor(h)

        if sample:
            action = dist.sample()
        else:
            action = dist.probs.argmax(dim=-1)

        return int(action.item())

    def update_repr(self, obs, next_obs, step):
        """Optimize the online encoder and prototype module."""

        z = self.encoder(obs)

        with torch.no_grad():

            next_z = self.encoder_target(next_obs)

        loss = self.proto(z, next_z)

        self.proto_optimizer.zero_grad()
        loss.backward()
        self.proto_optimizer.step()

        return loss.item()

    @torch.no_grad()
    def compute_reward(self, next_obs, step):
        """Compute intrinsic rewards using the online encoder."""

        z = self.encoder(next_obs)

        reward = self.proto.compute_reward(z)

        return reward

    def update_critic(
        self,
        obs,
        action,
        reward,
        next_obs,
        discount,
        step,
    ):
        """Optimize the twin critics.

        obs and next_obs are detached encoder representations.
        """

        with torch.no_grad():

            next_dist = self.actor(next_obs)

            target_q1, target_q2 = (
                self.critic_target(next_obs)
            )

            target_q = compute_critic_target(
                reward=reward,
                discount=discount,
                next_dist=next_dist,
                target_q1=target_q1,
                target_q2=target_q2,
                alpha=self.alpha,
            )

        q1, q2 = self.critic(obs)

        critic_loss = compute_critic_loss(
            q1=q1,
            q2=q2,
            action=action,
            target_q=target_q,
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss.item()

    def update_actor_and_alpha(self, obs, step):
        """Optimize the categorical actor and log-temperature."""

        dist = self.actor(obs)

        # The critics are fixed during the actor update.
        with torch.no_grad():

            q1, q2 = self.critic(obs)

        actor_loss = compute_actor_loss(
            dist=dist,
            q1=q1,
            q2=q2,
            alpha=self.alpha,
        )

        # Use the same pre-update policy for temperature learning,
        # as in the original ProtoRL implementation.
        alpha_loss = compute_temperature_loss(
            dist=dist,
            log_alpha=self.log_alpha,
            target_entropy=self.target_entropy,
        )

        entropy = dist.entropy().detach().mean().item()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        return (
            actor_loss.item(),
            alpha_loss.item(),
            entropy,
        )

    def update(self, replay_buffer, step):
        """Perform one task-agnostic ProtoRL learning update.

        Return None during replay-buffer warm-up.
        Otherwise, return detached training diagnostics.
        """

        if len(replay_buffer) < self.num_seed_steps:
            return None

        obs, action, next_obs, discount = (
            replay_buffer.sample(
                batch_size=self.batch_size,
                discount=self.discount,
                discount_mode=self.discount_mode,
            )
        )

        # Independently augment current and next observations.
        obs = self.aug(obs)
        next_obs = self.aug(next_obs)

        metrics = {}

        # Representation learning.
        if step % self.encoder_update_frequency == 0:

            metrics["repr_loss"] = self.update_repr(
                obs,
                next_obs,
                step,
            )

            soft_update_params(
                self.encoder,
                self.encoder_target,
                self.encoder_target_tau,
            )

        # Task-agnostic intrinsic reward.
        reward = self.compute_reward(
            next_obs,
            step,
        )

        metrics["intrinsic_reward_mean"] = (
            reward.mean().item()
        )

        # Decouple representation learning from SAC.
        with torch.no_grad():

            obs = self.encoder.encode(obs)
            next_obs = self.encoder.encode(next_obs)

        # Critic update.
        metrics["critic_loss"] = self.update_critic(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            discount=discount,
            step=step,
        )

        # Actor and temperature updates.
        if step % self.actor_update_frequency == 0:

            actor_loss, alpha_loss, entropy = (
                self.update_actor_and_alpha(
                    obs,
                    step,
                )
            )

            metrics["actor_loss"] = actor_loss
            metrics["alpha_loss"] = alpha_loss
            metrics["entropy"] = entropy

        # Target critic update.
        if step % self.critic_target_update_frequency == 0:

            soft_update_params(
                self.critic,
                self.critic_target,
                self.critic_target_tau,
            )

        metrics["alpha"] = self.alpha.detach().item()

        return metrics

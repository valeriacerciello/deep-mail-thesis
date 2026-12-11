
"""Integrated tests for the discrete ProtoRL agent."""

import math
import unittest

import numpy as np
import torch

from thesis.algorithms.discrete_protorl.agent import ProtoAgent

from thesis.algorithms.discrete_protorl.replay_buffer import (
    ReplayBuffer,
)

from thesis.algorithms.discrete_protorl.observation import (
    OBS_SHAPE,
)


class TestProtoAgent(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)
        np.random.seed(42)

        # Small networks for fast integrated tests.
        self.config = dict(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            device="cpu",
            batch_size=8,
            num_seed_steps=8,
            discount=0.9,
            discount_mode="constant",
            augmentation_padding=2,
            target_entropy=1.0,
            proj_dim=16,
            pred_dim=32,
            feature_dim=16,
            hidden_dim=32,
            hidden_depth=2,
            T=0.1,
            num_protos=4,
            num_iters=3,
            topk=3,
            queue_size=16,
            init_temperature=0.1,
            lr=1e-3,
            actor_update_frequency=2,
            critic_target_tau=0.01,
            critic_target_update_frequency=2,
            encoder_target_tau=0.05,
            encoder_update_frequency=2,
        )

        self.agent = ProtoAgent(**self.config)

        self.buffer = ReplayBuffer(
            obs_shape=OBS_SHAPE,
            num_actions=4,
            capacity=32,
            device="cpu",
        )

    def make_obs(self):

        return np.random.randint(
            0,
            256,
            size=OBS_SHAPE,
            dtype=np.uint8,
        )

    def fill_buffer(self, count=16):

        for i in range(count):

            self.buffer.add(
                obs=self.make_obs(),
                action=i % 4,
                next_obs=self.make_obs(),
                expert_reached_goal=(i % 5 == 0),
                horizon_reached=(i % 8 == 0),
            )

    def snapshot(self, module):
        """Copy the current parameters."""

        return {
            name: parameter.detach().clone()
            for name, parameter in module.named_parameters()
        }

    def assert_unchanged(self, module, before):

        for name, parameter in module.named_parameters():

            torch.testing.assert_close(
                parameter,
                before[name],
                rtol=0,
                atol=0,
            )

    def assert_changed(self, module, before):

        changed = any(
            not torch.equal(
                parameter.detach(),
                before[name],
            )
            for name, parameter in module.named_parameters()
        )

        self.assertTrue(changed)

    def assert_target_update(
        self,
        online,
        target,
        target_before,
        tau,
    ):
        """Verify the exact moving-average update."""

        online_parameters = dict(
            online.named_parameters()
        )

        for name, target_parameter in target.named_parameters():

            expected = (
                tau * online_parameters[name].detach()
                + (1.0 - tau) * target_before[name]
            )

            torch.testing.assert_close(
                target_parameter,
                expected,
            )

    def test_initialization(self):
        """Verify network initialization and target copying."""

        self.assertEqual(
            self.agent.encoder.repr_dim,
            2592,
        )

        self.assertAlmostEqual(
            self.agent.alpha.item(),
            0.1,
            places=6,
        )

        self.assertTrue(self.agent.log_alpha.is_leaf)

        self.assertTrue(
            self.agent.log_alpha.requires_grad
        )

        for online, target in (
            (
                self.agent.encoder,
                self.agent.encoder_target,
            ),
            (
                self.agent.critic,
                self.agent.critic_target,
            ),
        ):

            for online_p, target_p in zip(
                online.parameters(),
                target.parameters(),
            ):

                torch.testing.assert_close(
                    online_p,
                    target_p,
                    rtol=0,
                    atol=0,
                )

                self.assertNotEqual(
                    online_p.data_ptr(),
                    target_p.data_ptr(),
                )

                self.assertFalse(
                    target_p.requires_grad
                )

    def test_optimizer_parameter_groups(self):
        """Verify that optimizers own exactly the intended parameters."""

        agent = self.agent

        def parameter_ids(parameters):
            return {id(p) for p in parameters}

        def optimizer_ids(optimizer):

            return {
                id(p)
                for group in optimizer.param_groups
                for p in group["params"]
            }

        expected_groups = [
            (
                agent.actor_optimizer,
                parameter_ids(agent.actor.parameters()),
            ),
            (
                agent.critic_optimizer,
                parameter_ids(agent.critic.parameters()),
            ),
            (
                agent.proto_optimizer,
                parameter_ids(agent.encoder.parameters())
                | parameter_ids(agent.proto.parameters()),
            ),
            (
                agent.log_alpha_optimizer,
                {id(agent.log_alpha)},
            ),
        ]

        seen = set()

        for optimizer, expected in expected_groups:

            self.assertIsInstance(
                optimizer,
                torch.optim.Adam,
            )

            actual = optimizer_ids(optimizer)

            self.assertEqual(actual, expected)

            self.assertTrue(actual.isdisjoint(seen))

            seen.update(actual)

            for group in optimizer.param_groups:

                self.assertEqual(
                    group["lr"],
                    self.config["lr"],
                )

        target_ids = (
            parameter_ids(
                agent.encoder_target.parameters()
            )
            | parameter_ids(
                agent.critic_target.parameters()
            )
        )

        self.assertTrue(
            seen.isdisjoint(target_ids)
        )

    def test_action_selection(self):
        """Verify deterministic and stochastic discrete actions."""

        with torch.no_grad():

            final_layer = self.agent.actor.fc[-1]

            final_layer.weight.zero_()

            final_layer.bias.copy_(
                torch.tensor([0.0, 1.0, 3.0, -1.0])
            )

        obs = self.make_obs()

        greedy_action = self.agent.act(
            obs,
            sample=False,
        )

        self.assertIsInstance(greedy_action, int)
        self.assertEqual(greedy_action, 2)

        for _ in range(20):

            action = self.agent.act(
                obs,
                sample=True,
            )

            self.assertIsInstance(action, int)
            self.assertIn(action, range(4))

    def test_training_mode(self):
        """Verify training and evaluation modes."""

        modules = (
            self.agent.encoder,
            self.agent.actor,
            self.agent.critic,
            self.agent.proto,
        )

        self.agent.train(False)

        self.assertFalse(self.agent.training)

        for module in modules:
            self.assertFalse(module.training)

        self.agent.train(True)

        self.assertTrue(self.agent.training)

        for module in modules:
            self.assertTrue(module.training)

    def test_replay_warmup(self):
        """No learning may occur before sufficient data exists."""

        modules = (
            self.agent.encoder,
            self.agent.actor,
            self.agent.critic,
            self.agent.proto,
            self.agent.encoder_target,
            self.agent.critic_target,
        )

        before = [
            self.snapshot(module)
            for module in modules
        ]

        alpha_before = self.agent.log_alpha.detach().clone()

        queue_before = self.agent.proto.queue.clone()

        # Empty replay buffer.
        self.assertIsNone(
            self.agent.update(self.buffer, step=0)
        )

        # Replay buffer below minimum size.
        self.fill_buffer(count=7)

        self.assertIsNone(
            self.agent.update(self.buffer, step=7)
        )

        for module, parameters in zip(modules, before):

            self.assert_unchanged(
                module,
                parameters,
            )

        torch.testing.assert_close(
            self.agent.log_alpha,
            alpha_before,
        )

        torch.testing.assert_close(
            self.agent.proto.queue,
            queue_before,
        )

        self.assertEqual(
            self.agent.proto.queue_ptr.item(),
            0,
        )

        # Exactly at the minimum size, learning is allowed.
        self.fill_buffer(count=1)

        metrics = self.agent.update(
            self.buffer,
            step=8,
        )

        self.assertIsNotNone(metrics)

    def test_complete_learning_update(self):
        """Verify one complete update with all objectives enabled."""

        self.fill_buffer()

        agent = self.agent

        encoder_before = self.snapshot(agent.encoder)
        proto_before = self.snapshot(agent.proto)
        actor_before = self.snapshot(agent.actor)
        critic_before = self.snapshot(agent.critic)

        encoder_target_before = self.snapshot(
            agent.encoder_target
        )

        critic_target_before = self.snapshot(
            agent.critic_target
        )

        log_alpha_before = agent.log_alpha.item()

        # All update frequencies divide step=16.
        metrics = agent.update(
            self.buffer,
            step=16,
        )

        expected_keys = {
            "repr_loss",
            "intrinsic_reward_mean",
            "critic_loss",
            "actor_loss",
            "alpha_loss",
            "entropy",
            "alpha",
        }

        self.assertEqual(
            set(metrics),
            expected_keys,
        )

        for name, value in metrics.items():

            with self.subTest(metric=name):

                self.assertTrue(math.isfinite(value))

        self.assert_changed(
            agent.encoder,
            encoder_before,
        )

        self.assert_changed(
            agent.proto,
            proto_before,
        )

        self.assert_changed(
            agent.actor,
            actor_before,
        )

        self.assert_changed(
            agent.critic,
            critic_before,
        )

        self.assertNotEqual(
            agent.log_alpha.item(),
            log_alpha_before,
        )

        self.assertGreater(
            agent.alpha.item(),
            0.0,
        )

        # Exactly one queue update.
        self.assertEqual(
            agent.proto.queue_ptr.item(),
            4,
        )

        self.assert_target_update(
            agent.encoder,
            agent.encoder_target,
            encoder_target_before,
            agent.encoder_target_tau,
        )

        self.assert_target_update(
            agent.critic,
            agent.critic_target,
            critic_target_before,
            agent.critic_target_tau,
        )

    def test_update_frequencies(self):
        """Verify independently scheduled network updates."""

        config = {
            **self.config,
            "encoder_update_frequency": 2,
            "actor_update_frequency": 3,
            "critic_target_update_frequency": 4,
        }

        agent = ProtoAgent(**config)

        self.fill_buffer()

        for step in (17, 18, 19, 20):

            with self.subTest(step=step):

                encoder_before = self.snapshot(
                    agent.encoder
                )

                encoder_target_before = self.snapshot(
                    agent.encoder_target
                )

                actor_before = self.snapshot(
                    agent.actor
                )

                critic_before = self.snapshot(
                    agent.critic
                )

                critic_target_before = self.snapshot(
                    agent.critic_target
                )

                alpha_before = agent.log_alpha.item()

                pointer_before = (
                    agent.proto.queue_ptr.item()
                )

                metrics = agent.update(
                    self.buffer,
                    step=step,
                )

                # Critic and intrinsic reward are updated every time.
                self.assertIn("critic_loss", metrics)

                self.assertIn(
                    "intrinsic_reward_mean",
                    metrics,
                )

                self.assert_changed(
                    agent.critic,
                    critic_before,
                )

                self.assertEqual(
                    agent.proto.queue_ptr.item(),
                    (pointer_before + 4) % 16,
                )

                # Encoder update frequency.
                if step % 2 == 0:

                    self.assertIn("repr_loss", metrics)

                    self.assert_changed(
                        agent.encoder,
                        encoder_before,
                    )

                    self.assert_target_update(
                        agent.encoder,
                        agent.encoder_target,
                        encoder_target_before,
                        agent.encoder_target_tau,
                    )

                else:

                    self.assertNotIn(
                        "repr_loss",
                        metrics,
                    )

                    self.assert_unchanged(
                        agent.encoder,
                        encoder_before,
                    )

                    self.assert_unchanged(
                        agent.encoder_target,
                        encoder_target_before,
                    )

                # Actor and temperature update frequency.
                if step % 3 == 0:

                    self.assertIn("actor_loss", metrics)
                    self.assertIn("alpha_loss", metrics)

                    self.assert_changed(
                        agent.actor,
                        actor_before,
                    )

                    self.assertNotEqual(
                        agent.log_alpha.item(),
                        alpha_before,
                    )

                else:

                    self.assertNotIn(
                        "actor_loss",
                        metrics,
                    )

                    self.assertNotIn(
                        "alpha_loss",
                        metrics,
                    )

                    self.assert_unchanged(
                        agent.actor,
                        actor_before,
                    )

                    self.assertEqual(
                        agent.log_alpha.item(),
                        alpha_before,
                    )

                # Target critic update frequency.
                if step % 4 == 0:

                    self.assert_target_update(
                        agent.critic,
                        agent.critic_target,
                        critic_target_before,
                        agent.critic_target_tau,
                    )

                else:

                    self.assert_unchanged(
                        agent.critic_target,
                        critic_target_before,
                    )

    def test_gradient_isolation(self):
        """Verify separation of representation learning and SAC."""

        self.fill_buffer()

        agent = self.agent

        obs, action, next_obs, discount = (
            self.buffer.sample(
                batch_size=8,
                discount=0.9,
            )
        )

        # Representation learning must train the online encoder
        # and prototype module only.
        agent.update_repr(
            obs,
            next_obs,
            step=16,
        )

        for module in (agent.encoder, agent.proto):

            for parameter in module.parameters():

                self.assertIsNotNone(
                    parameter.grad
                )

                self.assertTrue(
                    torch.isfinite(parameter.grad).all()
                )

        for module in (
            agent.actor,
            agent.critic,
            agent.encoder_target,
            agent.critic_target,
        ):

            for parameter in module.parameters():
                self.assertIsNone(parameter.grad)

        self.assertIsNone(agent.log_alpha.grad)

        # Clear representation gradients before testing SAC.
        agent.proto_optimizer.zero_grad(
            set_to_none=True
        )

        reward = agent.compute_reward(
            next_obs,
            step=16,
        )

        self.assertFalse(reward.requires_grad)

        with torch.no_grad():

            h = agent.encoder.encode(obs)

            next_h = agent.encoder.encode(next_obs)

        agent.update_critic(
            obs=h,
            action=action,
            reward=reward,
            next_obs=next_h,
            discount=discount,
            step=16,
        )

        for parameter in agent.critic.parameters():

            self.assertIsNotNone(parameter.grad)

        for module in (
            agent.encoder,
            agent.proto,
            agent.actor,
            agent.encoder_target,
            agent.critic_target,
        ):

            for parameter in module.parameters():
                self.assertIsNone(parameter.grad)

        self.assertIsNone(agent.log_alpha.grad)

        # Clear critic gradients before testing actor learning.
        agent.critic_optimizer.zero_grad(
            set_to_none=True
        )

        agent.update_actor_and_alpha(
            h,
            step=16,
        )

        for parameter in agent.actor.parameters():

            self.assertIsNotNone(parameter.grad)

        self.assertIsNotNone(agent.log_alpha.grad)

        for module in (
            agent.encoder,
            agent.proto,
            agent.critic,
            agent.encoder_target,
            agent.critic_target,
        ):

            for parameter in module.parameters():
                self.assertIsNone(parameter.grad)

    def test_multistep_training(self):
        """Verify repeated learning updates remain numerically finite."""

        self.fill_buffer()

        for step in range(16, 24):

            metrics = self.agent.update(
                self.buffer,
                step,
            )

            for name, value in metrics.items():

                with self.subTest(
                    step=step,
                    metric=name,
                ):

                    self.assertTrue(
                        math.isfinite(value)
                    )

            self.assertGreater(
                self.agent.alpha.item(),
                0.0,
            )

            for module in (
                self.agent.encoder,
                self.agent.actor,
                self.agent.critic,
                self.agent.proto,
                self.agent.encoder_target,
                self.agent.critic_target,
            ):

                for parameter in module.parameters():

                    self.assertTrue(
                        torch.isfinite(parameter).all()
                    )

            self.assertTrue(
                torch.isfinite(
                    self.agent.proto.queue
                ).all()
            )

        # Eight updates of four candidates in a queue of size 16.
        self.assertEqual(
            self.agent.proto.queue_ptr.item(),
            0,
        )

    def test_invalid_configuration(self):
        """Reject invalid agent hyperparameters."""

        invalid_configs = [
            {"batch_size": 0},
            {"num_seed_steps": 0},
            {"actor_update_frequency": 0},
            {"discount": 1.5},
            {"discount_mode": "unknown"},
            {"target_entropy": 2.0},
            {"init_temperature": 0.0},
            {"encoder_target_tau": -0.1},
        ]

        for changes in invalid_configs:

            with self.subTest(changes=changes):

                config = {
                    **self.config,
                    **changes,
                }

                with self.assertRaises(ValueError):
                    ProtoAgent(**config)


if __name__ == "__main__":
    unittest.main()

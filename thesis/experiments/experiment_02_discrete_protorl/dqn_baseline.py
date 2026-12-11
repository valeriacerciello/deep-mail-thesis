
"""Fixed expert-budget adaptation of the original DQN-Explore.

Reuse the original MAIL DQN and replay buffer, preserving
the uncertainty reward, trajectory-level learning schedule,
and log-determinant outer-iteration criterion.
"""

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from additional_experiments.deep_mail import (
    DQN,
    ReplayBuffer,
)

from thesis.algorithms.discrete_protorl.observation import (
    IMAGE_SIZE,
    preprocess_bc,
)

from thesis.algorithms.discrete_protorl.exploration import (
    ExpertExample,
    ExplorationResult,
)


@torch.no_grad()
def sample_explorer_action(dqn, state, temperature):
    """Original MAIL Boltzmann action-selection mechanism."""

    q_values = dqn.get_all_q_values(
        state.unsqueeze(0)
    ).squeeze(0)

    num_actions = dqn.n_actions

    fallback = not torch.isfinite(q_values).all().item()

    if fallback:

        probabilities = np.full(
            num_actions,
            1.0 / num_actions,
        )

    else:

        logits = torch.clamp(
            q_values / temperature,
            min=-50,
            max=50,
        )

        probabilities = (
            F.softmax(logits, dim=0)
            .cpu()
            .numpy()
        )

        if not np.isfinite(probabilities).all():

            fallback = True

            probabilities = np.full(
                num_actions,
                1.0 / num_actions,
            )

    action = int(
        np.random.choice(
            num_actions,
            p=probabilities,
        )
    )

    return action, fallback


@torch.no_grad()
def compute_frozen_features_and_reward(
    frozen_dqn,
    state,
    action,
    lambda_inverse,
):
    """Original feature-based intrinsic reward."""

    action_tensor = torch.tensor(
        [action],
        dtype=torch.long,
        device=state.device,
    )

    action_one_hot = F.one_hot(
        action_tensor,
        num_classes=frozen_dqn.n_actions,
    ).float()

    features = (
        frozen_dqn._get_inner_layers_embedding(
            state.unsqueeze(0),
            action_one_hot,
        )
    )

    reward = torch.sqrt(
        torch.einsum(
            "bi,ij,bj->b",
            features,
            lambda_inverse,
            features,
        )
    ).item()

    if not math.isfinite(reward):
        raise RuntimeError(
            "Non-finite DQN exploration reward"
        )

    return features, reward


@torch.no_grad()
def rebuild_uncertainty_matrix(
    dqn,
    replay_buffer,
    identity_matrix,
    beta,
):
    """Reconstruct Lambda using current DQN features."""

    if len(replay_buffer) == 0:
        return beta * identity_matrix

    transitions = list(replay_buffer.memory)

    states = torch.stack([
        transition.state
        for transition in transitions
    ])

    actions = torch.stack([
        transition.action
        for transition in transitions
    ])

    actions_one_hot = F.one_hot(
        actions,
        num_classes=dqn.n_actions,
    ).float()

    features = dqn._get_inner_layers_embedding(
        states,
        actions_one_hot,
    )

    return (
        features.T @ features
        + beta * identity_matrix
    )


def collect_dqn_expert_data(
    env,
    *,
    budget,
    device,
    hidden_dim=128,
    replay_capacity=1000,
    batch_size=64,
    gamma=0.9,
    lr=1e-3,
    tau=0.005,
    beta=0.1,
    temperature=1.0,
    gradient_steps=20,
    t_max=1000,
):
    """Collect exactly budget expert-labelled transitions.

    Each call creates an independent original MAIL DQN
    explorer interacting with one fixed expert.

    The outer-iteration count is determined by the
    expert-label budget rather than a fixed K.
    """

    positive_integers = {
        "budget": budget,
        "hidden_dim": hidden_dim,
        "replay_capacity": replay_capacity,
        "batch_size": batch_size,
        "gradient_steps": gradient_steps,
        "t_max": t_max,
    }

    for name, value in positive_integers.items():

        if not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{name} must be a positive integer"
            )

    if replay_capacity < batch_size:
        raise ValueError(
            "Replay capacity must be at least batch size"
        )

    positive_scalars = {
        "beta": beta,
        "temperature": temperature,
        "lr": lr,
    }

    for name, value in positive_scalars.items():

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be positive and finite"
            )

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("Gamma must be in [0, 1]")

    if not 0.0 <= tau <= 1.0:
        raise ValueError("Tau must be in [0, 1]")

    device = torch.device(device)

    # Original MAIL DQN and target network.
    dqn = DQN(
        image_size=IMAGE_SIZE,
        in_channels=3,
        n_actions=env.num_actions,
        hidden_dim=hidden_dim,
        tau=tau,
    ).to(device)

    target_dqn = copy.deepcopy(dqn)

    replay_buffer = ReplayBuffer(
        capacity=replay_capacity
    )

    # Original uncertainty-matrix initialization.
    identity_matrix = torch.eye(
        hidden_dim,
        device=device,
    )

    lambda_matrix = beta * identity_matrix

    examples = []
    training_metrics = []

    episode_idx = 0
    outer_iteration = 0

    # Replace fixed K with an exact interaction budget.
    while len(examples) < budget:

        frozen_dqn = copy.deepcopy(dqn)

        lambda_inverse = torch.linalg.inv(
            lambda_matrix
        )

        lambda_new = lambda_matrix.clone()

        initial_logdet = torch.logdet(
            lambda_matrix
        ).item()

        if not math.isfinite(initial_logdet):
            raise RuntimeError(
                "Invalid initial uncertainty matrix"
            )

        current_logdet = initial_logdet

        trajectories_collected = 0

        # Original outer-iteration stopping criterion.
        while (
            len(examples) < budget
            and trajectories_collected < t_max
            and current_logdet
            <= initial_logdet + math.log(2.0)
        ):

            raw_obs, state_idx = env.reset()

            trajectory_features = []
            trajectory_rewards = []

            fallback_count = 0

            # Collect one trajectory.
            for _ in range(env.horizon):

                # Original DQN preprocessing on its device.
                state = preprocess_bc(
                    raw_obs,
                    device=device,
                )

                # Shared CPU preprocessing for BC.
                bc_state = preprocess_bc(
                    raw_obs,
                    device="cpu",
                )

                action, fallback = (
                    sample_explorer_action(
                        dqn,
                        state,
                        temperature,
                    )
                )

                fallback_count += int(fallback)

                features, reward = (
                    compute_frozen_features_and_reward(
                        frozen_dqn,
                        state,
                        action,
                        lambda_inverse,
                    )
                )

                trajectory_features.append(features)
                trajectory_rewards.append(reward)

                # Exactly one expert query.
                result = env.step(action)

                next_state = preprocess_bc(
                    result.observation,
                    device=device,
                )

                # Original replay transition format.
                replay_buffer.push(
                    state,
                    torch.tensor(
                        action,
                        dtype=torch.long,
                        device=device,
                    ),
                    torch.tensor(
                        result.expert_action,
                        dtype=torch.long,
                        device=device,
                    ),
                    torch.tensor(
                        reward,
                        dtype=torch.float32,
                        device=device,
                    ),
                    next_state,
                    state_idx,
                )

                # Separate unlimited expert dataset.
                examples.append(
                    ExpertExample(
                        state=bc_state,
                        expert_action=torch.tensor(
                            result.expert_action,
                            dtype=torch.long,
                            device="cpu",
                        ),
                        state_idx=state_idx,
                        episode_idx=episode_idx,
                    )
                )

                if len(examples) == budget:
                    break

                if result.done:
                    break

                raw_obs = result.observation
                state_idx = result.next_state_idx

            # Preserve the original trajectory-level
            # DQN training procedure.
            actual_gradient_steps = (
                gradient_steps
                if len(replay_buffer) >= batch_size
                else 0
            )

            dqn.train_on_replay_buffer(
                replay_buffer,
                target_dqn,
                epochs=gradient_steps,
                batch_size=batch_size,
                gamma=gamma,
                lr=lr,
                device=device,
            )

            # Accumulate features extracted by the frozen DQN.
            phi_batch = torch.cat(
                trajectory_features,
                dim=0,
            )

            lambda_new += phi_batch.T @ phi_batch

            current_logdet = torch.logdet(
                lambda_new
            ).item()

            if not math.isfinite(current_logdet):
                raise RuntimeError(
                    "Non-finite uncertainty log-determinant"
                )

            training_metrics.append(
                (
                    len(examples) - 1,
                    {
                        "outer_iteration": outer_iteration,
                        "episode_idx": episode_idx,
                        "trajectory_length": len(
                            trajectory_rewards
                        ),
                        "intrinsic_reward_mean": float(
                            np.mean(trajectory_rewards)
                        ),
                        "gradient_steps": actual_gradient_steps,
                        "replay_size": len(replay_buffer),
                        "logdet_increase": (
                            current_logdet - initial_logdet
                        ),
                        "uniform_fallback_count": fallback_count,
                    },
                )
            )

            trajectories_collected += 1
            episode_idx += 1

        # Original end-of-outer-iteration reconstruction.
        lambda_matrix = rebuild_uncertainty_matrix(
            dqn,
            replay_buffer,
            identity_matrix,
            beta,
        )

        outer_iteration += 1

    return ExplorationResult(
        expert_idx=env.expert_idx,
        examples=examples,
        training_metrics=training_metrics,
    )

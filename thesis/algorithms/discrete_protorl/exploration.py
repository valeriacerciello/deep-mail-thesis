
"""Task-agnostic ProtoRL exploration for MAIL."""

from dataclasses import dataclass

import numpy as np
import torch

from .observation import (
    preprocess_bc,
    preprocess_protorl,
)


@dataclass
class ExpertExample:
    """One expert-labelled observation."""

    state: torch.Tensor
    expert_action: torch.Tensor
    state_idx: int
    episode_idx: int


@dataclass
class ExplorationResult:
    """Expert data and diagnostics from one exploration run."""

    expert_idx: int
    examples: list
    training_metrics: list

    def to_bc_dataset(self):
        """Return the dataset expected by CNN-based MAIL BC."""

        return [
            (example.state, example.expert_action)
            for example in self.examples
        ]


def collect_expert_data(
    env,
    agent,
    replay_buffer,
    *,
    budget,
    num_random_steps,
):
    """Collect exactly budget expert-labelled transitions.

    The explorer interacts with a fixed expert in an induced MDP.

    A freshly initialized agent and replay buffer must be
    provided for each independent exploration run.
    """

    if not isinstance(budget, int) or budget <= 0:
        raise ValueError("Budget must be a positive integer")

    if (
        not isinstance(num_random_steps, int)
        or num_random_steps < 0
    ):
        raise ValueError(
            "Random exploration steps must be non-negative"
        )

    if len(replay_buffer) != 0:
        raise ValueError(
            "Exploration requires an empty replay buffer"
        )

    if replay_buffer.capacity < agent.num_seed_steps:
        raise ValueError(
            "Replay capacity is smaller than learning warm-up"
        )

    if not (
        env.num_actions
        == agent.num_actions
        == replay_buffer.num_actions
    ):
        raise ValueError("Inconsistent action spaces")

    examples = []
    training_metrics = []

    episode_idx = 0

    agent.train(True)

    raw_obs, state_idx = env.reset()

    obs = preprocess_protorl(raw_obs)

    for step in range(budget):

        # Prepare the BC observation before the transition.
        bc_state = preprocess_bc(
            raw_obs,
            device="cpu",
        )

        # Select the explorer action.
        if step < num_random_steps:

            action = int(
                np.random.randint(env.num_actions)
            )

        else:

            previous_mode = agent.training

            agent.train(False)

            try:
                action = agent.act(
                    obs,
                    sample=True,
                )

            finally:
                agent.train(previous_mode)

        # Preserve the original ProtoRL update ordering:
        # learn from previously collected transitions.
        metrics = agent.update(
            replay_buffer,
            step,
        )

        if metrics is not None:

            training_metrics.append(
                (step, metrics)
            )

        # Sample the expert action and execute the joint move.
        result = env.step(action)

        next_raw_obs = result.observation

        next_obs = preprocess_protorl(
            next_raw_obs
        )

        # Store the transition used to train ProtoRL.
        replay_buffer.add(
            obs=obs,
            action=action,
            next_obs=next_obs,
            expert_reached_goal=result.expert_reached_goal,
            horizon_reached=result.horizon_reached,
        )

        # Store the expert label associated with the
        # PRE-transition observation.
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

        # Stop immediately once the budget is exhausted.
        if step + 1 == budget:
            break

        # Reset only when the current episode has ended.
        if result.done:

            episode_idx += 1

            raw_obs, state_idx = env.reset()

            obs = preprocess_protorl(
                raw_obs
            )

        else:

            raw_obs = next_raw_obs
            obs = next_obs

            state_idx = result.next_state_idx

    return ExplorationResult(
        expert_idx=env.expert_idx,
        examples=examples,
        training_metrics=training_metrics,
    )

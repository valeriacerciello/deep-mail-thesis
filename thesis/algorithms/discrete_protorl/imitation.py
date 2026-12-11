
"""Behaviour-cloning integration for discrete ProtoRL exploration.

Reuse the original MAIL behavioural cloning implementation
without modifying its architecture or learning objective.
"""

from dataclasses import dataclass

import numpy as np
import torch

from additional_experiments.bc import (
    BehavioralCloningSingleAgent,
)

from .observation import preprocess_bc


@dataclass
class ImitationResult:
    """Learned imitation policy and training diagnostics."""

    expert_idx: int
    policy_table: np.ndarray
    final_minibatch_loss: float
    num_examples: int


def _validate_budget(result, budget):
    """Ensure that the requested expert-data budget is available."""

    if not isinstance(budget, int) or budget <= 0:
        raise ValueError("Budget must be a positive integer")

    if budget > len(result.examples):
        raise ValueError(
            "Requested budget exceeds available expert data"
        )


@torch.no_grad()
def extract_policy_table(
    policy_net,
    grid_game,
    num_actions,
    device,
):
    """Evaluate the trained CNN at every joint state."""

    num_states = len(grid_game.all_states)

    policy_table = np.zeros(
        (num_states, num_actions),
        dtype=np.float64,
    )

    policy_net.eval()

    for state_idx in range(num_states):

        raw_obs = grid_game.render(
            state=state_idx
        )

        state_tensor = preprocess_bc(
            raw_obs,
            device=device,
        ).unsqueeze(0)

        action_probs = policy_net.get_action_probs(
            state_tensor
        )

        policy_table[state_idx] = (
            action_probs.cpu().numpy()
        )

    return policy_table


def train_bc_policy(
    grid_game,
    result,
    *,
    budget,
    epochs,
    device,
    batch_size=64,
):
    """Train a fresh original MAIL CNN on one expert dataset.

    The budget is measured in expert-labelled transitions,
    not in trajectories.

    Use the first budget examples in collection order.
    """

    _validate_budget(result, budget)

    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("Epochs must be a positive integer")

    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")

    if result.expert_idx not in (0, 1):
        raise ValueError("Invalid expert index")

    players = (
        grid_game.get_player_0(),
        grid_game.get_player_1(),
    )

    num_states = len(grid_game.all_states)

    num_actions = len(
        players[result.expert_idx].movements
    )

    # Select an exact chronological prefix.
    dataset = result.to_bc_dataset()[:budget]

    # Create a fresh imitation learner for each training call.
    learner = BehavioralCloningSingleAgent(
        num_states=num_states,
        num_actions=num_actions,
        cnn_policy=True,
    )

    policy_net, loss = learner.train(
        dataset,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
    )

    policy_table = extract_policy_table(
        policy_net=policy_net,
        grid_game=grid_game,
        num_actions=num_actions,
        device=device,
    )

    return ImitationResult(
        expert_idx=result.expert_idx,
        policy_table=policy_table,
        final_minibatch_loss=float(loss),
        num_examples=len(dataset),
    )


def train_bc_policies(
    grid_game,
    result_a,
    result_b,
    *,
    budget,
    epochs,
    device,
    batch_size=64,
):
    """Train both imitation policies at an equal expert-data budget.

    Returns:
        (player_1_result, player_2_result)

    Results are ordered by expert identity, independently
    of the order in which they were supplied.
    """

    results = {
        result_a.expert_idx: result_a,
        result_b.expert_idx: result_b,
    }

    if set(results) != {0, 1}:
        raise ValueError(
            "One exploration result per expert is required"
        )

    # Validate both budgets before beginning either training run.
    _validate_budget(results[0], budget)
    _validate_budget(results[1], budget)

    player_1_result = train_bc_policy(
        grid_game,
        results[0],
        budget=budget,
        epochs=epochs,
        device=device,
        batch_size=batch_size,
    )

    player_2_result = train_bc_policy(
        grid_game,
        results[1],
        budget=budget,
        epochs=epochs,
        device=device,
        batch_size=batch_size,
    )

    return player_1_result, player_2_result

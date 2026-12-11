
import os
import logging
import random
import numpy as np
import torch

from pathlib import Path

from environments.grid_world import (
    GridZeroSum,
    convert_gridzero_to_markov_game
)
from environments.player import Player

from thesis.algorithms.deep_mail_protorl import DeepProtoMAIL
from additional_experiments.utils import calc_exploitability_true_both


# ============================================================
# 1. Experiment configuration
# ============================================================

SEED = int(os.environ.get("MAIL_SEED", "42"))
GAMMA = 0.9
HORIZON = 16
INTERACTION_BUDGET = 160
DATASET_SIZES = [1, 5, 10]
BC_EPOCHS = 20

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)
logger = logging.getLogger("ProtoRLPilot")

logger.info(f"Using device: {device}")


# ============================================================
# 2. Gridworld setup
# ============================================================

movements = ["left", "right", "up", "down"]

game = GridZeroSum(
    length=5,
    width=5,
    players=[
        Player(position=None, movements=movements),
        Player(position=None, movements=movements)
    ],
    reward_coordinates=[[0, 4]],
    reward_value=1,
    gamma=GAMMA,
    starting_state=[[3, 0], [4, 1]]
)

R, P, params = convert_gridzero_to_markov_game(game)

num_states = params["num_states"]

initial_state = game.all_states.index(
    [[3, 0], [4, 1]]
)

initial_dist = np.zeros(num_states)
initial_dist[initial_state] = 1.0


# ============================================================
# 3. Load expert policies
# ============================================================

expert_path = Path(
    "grid_expert_policies/"
    "expert_policies_s600_a1_4_a2_4_gamma0.90.npz"
)

with np.load(expert_path) as data:
    expert_p1 = data["mu_E_vi"].copy()
    expert_p2 = data["nu_E_vi"].copy()

assert expert_p1.shape == (num_states, 4)
assert expert_p2.shape == (num_states, 4)

logger.info("Expert policies loaded successfully.")


# ============================================================
# 4. Initialize ProtoRL-MAIL
# ============================================================

solver = DeepProtoMAIL(
    K=1,
    num_states=num_states,
    num_actions_p1=4,
    num_actions_p2=4,
    expert_policy_p1=expert_p1,
    expert_policy_p2=expert_p2,
    transition_P=P,
    initial_state_sampler=lambda: initial_state,
    image_size=32,
    in_channels=3,
    grid_game=game,
    dqn_hidden_dim=128,
    batch_size=32,
    gamma=GAMMA,
    bc_cnn=True,
    device=device,
    save_buffers=False
)


# ============================================================
# 5. Run exploration and behavioral cloning
# ============================================================


# Zero-reward control: preserve encoder training and queue updates.
original_reward_fn = solver._compute_proto_reward

def zero_intrinsic_reward(next_obs, player_id):
    reward = original_reward_fn(next_obs, player_id)
    return torch.zeros_like(reward)

solver._compute_proto_reward = zero_intrinsic_reward

policies, losses, counts = solver.run(
    horizon=HORIZON,
    epochs=BC_EPOCHS,
    gradient_steps=1,
    interaction_budget=INTERACTION_BUDGET,
    dataset_sizes=DATASET_SIZES,
    logger=logger
)


# ============================================================
# Exploration coverage
# ============================================================

print("\nEXPLORATION COVERAGE")

for player_id in (1, 2):
    buffer = getattr(
        solver,
        f"trajectory_buffer_p{player_id}"
    )

    transitions = buffer.get_all_transitions()

    state_ids = [
        int(transition.state_idx)
        for transition in transitions
    ]

    unique_states = len(set(state_ids))
    coverage = 100 * unique_states / num_states

    print(
        f"Player {player_id}: "
        f"{unique_states}/{num_states} states "
        f"({coverage:.2f}%), "
        f"{len(state_ids)} transitions"
    )



# ============================================================
# 6. Evaluate corrected exploitability
# ============================================================

print("\n" + "=" * 60)
print("ZERO-REWARD CONTROL RESULTS")
print("=" * 60)

for size, (mu, nu), loss_pair, count_pair in zip(
    DATASET_SIZES, policies, losses, counts
):
    exploitability = calc_exploitability_true_both(
        mu_pi=mu,
        nu_pi=nu,
        reward=R,
        transition=P,
        initial_dist=initial_dist,
        gamma=GAMMA
    )

    print(f"\nBC trajectories per player: {size}")
    print(f"Expert-labelled samples: {count_pair}")
    print(f"BC losses: {loss_pair}")
    print(f"Exploitability: {exploitability:.8f}")

print("\nPilot experiment completed!")


# Save trajectories for the reward-ablation comparison.
import json
import hashlib

trace = {}

for player_id in (1, 2):
    trajectories = getattr(
        solver, f"trajectory_buffer_p{player_id}"
    ).get_trajectories()

    trace[str(player_id)] = [
        [
            [
                int(t.state_idx),
                int(t.action.item()),
                int(t.expert_action.item()),
                hashlib.sha256(
                    t.next_state.detach().cpu().numpy().tobytes()
                ).hexdigest()[:16]
            ]
            for t in trajectory
        ]
        for trajectory in trajectories
    ]

path = Path("thesis/results/experiment_01_protorl_dqn/trajectories/zero_reward_trajectories_seed" + str(SEED) + ".json")
path.write_text(json.dumps(trace))

print("Saved trajectory comparison data:", path)

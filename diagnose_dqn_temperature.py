import os
import random
import numpy as np
import torch
import torch.nn.functional as F

from environments.grid_world import GridZeroSum, convert_gridzero_to_markov_game
from environments.player import Player
from additional_experiments.deep_mail_protorl import DeepProtoMAIL

# Same configuration as the pilot
SEED = int(os.environ.get("PROTO_SEED", "42"))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

game = GridZeroSum(
    length=5,
    width=5,
    players=[
        Player(position=None, movements=["left", "right", "up", "down"]),
        Player(position=None, movements=["left", "right", "up", "down"])
    ],
    reward_coordinates=[[0, 4]],
    reward_value=1,
    gamma=0.9,
    starting_state=[[3, 0], [4, 1]]
)

R, P, params = convert_gridzero_to_markov_game(game)
num_states = params["num_states"]
initial_state = game.all_states.index([[3, 0], [4, 1]])

with np.load(
    "grid_expert_policies/expert_policies_s600_a1_4_a2_4_gamma0.90.npz"
) as data:
    expert_p1 = data["mu_E_vi"].copy()
    expert_p2 = data["nu_E_vi"].copy()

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
    gamma=0.9,
    bc_cnn=True,
    device=device,
    save_buffers=False
)


mode = os.environ.get("PROTO_MODE", "trained")

if mode == "frozen":
    solver._update_proto_representation = lambda player_id: None


# Evaluate DQN on the same states before and after exploration.
observations = torch.stack([
    solver._render_observation(i).cpu()
    for i in range(num_states)
])

def inspect_policy(stage):
    dqn = solver.dqn_p1
    was_training = dqn.training
    dqn.eval()

    with torch.no_grad():
        q = torch.cat([
            dqn.get_all_q_values(batch.to(device)).cpu()
            for batch in observations.split(64)
        ])

        probs = torch.softmax(
            torch.clamp(q / solver.temperature, -50, 50),
            dim=1
        )

        max_probs = probs.max(dim=1).values
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        q_range = q.max(dim=1).values - q.min(dim=1).values

    dqn.train(was_training)

    print(f"\\n{stage}")
    print("Mean maximum action probability:", max_probs.mean().item())
    print("Mean action entropy:", entropy.mean().item())
    print("Mean Q-value range:", q_range.mean().item())
    print("States with max probability > 0.30:",
          int((max_probs > 0.30).sum().item()), "/", num_states)


inspect_policy("BEFORE EXPLORATION")

stats = solver._run_proto_exploration(
    player_id=1,
    horizon=16,
    interaction_budget=160,
    gradient_steps=1
)

transitions = solver.trajectory_buffer_p1.get_all_transitions()
visited = {int(t.state_idx) for t in transitions}

print(
    f"RESULT: seed={SEED}, mode={mode}, "
    f"states={len(visited)}, "
    f"coverage={100 * len(visited) / num_states:.2f}%, "
    f"representation_updates={stats['representation_updates']}"
)


inspect_policy("AFTER EXPLORATION")


# ============================================================
# Temperature sensitivity of the FINAL trained DQN
# ============================================================

dqn = solver.dqn_p1
dqn.eval()

with torch.no_grad():
    q = torch.cat([
        dqn.get_all_q_values(batch.to(device)).cpu()
        for batch in observations.split(64)
    ])

visited = sorted({
    int(t.state_idx)
    for t in solver.trajectory_buffer_p1.get_all_transitions()
})

print("\nTEMPERATURE SENSITIVITY")
print("Visited states:", len(visited))

for temperature in (1.0, 0.1, 0.01):
    probabilities = torch.softmax(q / temperature, dim=1)

    max_prob = probabilities.max(dim=1).values

    print(
        f"T={temperature}: "
        f"mean max probability (all states)="
        f"{max_prob.mean().item():.4f}, "
        f"(visited states)="
        f"{max_prob[visited].mean().item():.4f}"
    )

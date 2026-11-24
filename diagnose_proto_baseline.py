import copy
import random
import numpy as np
import torch
import torch.nn.functional as F

from environments.grid_world import GridZeroSum, convert_gridzero_to_markov_game
from environments.player import Player
from additional_experiments.deep_mail_protorl import DeepProtoMAIL

# Same configuration as the pilot
SEED = 42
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

initial_encoder = copy.deepcopy(solver.proto_encoder_p1).eval()

# Fixed observations: evaluate exactly the same states before and after.
observations = torch.stack([
    solver._render_observation(i).cpu()
    for i in range(num_states)
])

# Ground-truth player coordinates for each joint state.
coordinates = np.asarray(game.all_states).reshape(num_states, 4)
state_distances = np.abs(
    coordinates[:, None, :] - coordinates[None, :, :]
).sum(axis=2)

near = state_distances == 1
far = state_distances >= 8

def evaluate(stage):
    encoder = solver.proto_encoder_p1
    encoder.eval()

    with torch.no_grad():
        representations = torch.cat([
            encoder(batch.to(device)).cpu()
            for batch in observations.split(64)
        ], dim=0)

        # Same normalization used by the novelty queue.
        representations = F.normalize(representations, dim=1)
        distances = torch.cdist(
            representations, representations
        ).numpy()

    print(f"\n{stage}")
    print(
        "Mean representation variability:",
        f"{representations.std(dim=0).mean().item():.6f}"
    )
    print(
        "Mean distance between nearby states:",
        f"{distances[near].mean():.6f}"
    )
    print(
        "Mean distance between distant states:",
        f"{distances[far].mean():.6f}"
    )
    print(
        "Distant / nearby distance ratio:",
        f"{distances[far].mean() / max(distances[near].mean(), 1e-12):.6f}"
    )

print("Device:", device)
print("Number of states:", num_states)

evaluate("BEFORE TRAINING")

stats = solver._run_proto_exploration(
    player_id=1,
    horizon=16,
    interaction_budget=160,
    gradient_steps=1
)

print("\nEXPLORATION STATISTICS")
print(stats)

evaluate("AFTER TRAINING")

# ============================================================
# Novelty diagnostic: visited vs. unvisited states
# ============================================================

transitions = (
    solver.trajectory_buffer_p1.get_all_transitions()
)

visited = set()

for transition in transitions:
    visited.add(int(transition.state_idx))

    # Include next states when their indices are recorded.
    if hasattr(transition, "next_state_idx"):
        visited.add(int(transition.next_state_idx))

visited_indices = sorted(visited)
unvisited_indices = sorted(set(range(num_states)) - visited)

encoder = solver.proto_encoder_p1
queue = solver.proto_novelty_p1

encoder.eval()

with torch.no_grad():

    # Encode every gridworld state using the FINAL encoder.
    z = torch.cat([
        encoder(batch.to(device))
        for batch in observations.split(64)
    ], dim=0)

    z = F.normalize(z, dim=1)

    # Use existing queue entries without changing the queue.
    filled = int(queue.queue_filled.item())
    stored = queue.queue[:filled].detach()

    distances = torch.cdist(z, stored, p=2)

    # Same k=3 novelty rule as our implementation.
    rewards = distances.topk(
        k=3,
        dim=1,
        largest=False
    ).values[:, -1].cpu().numpy()

visited_rewards = rewards[visited_indices]
unvisited_rewards = rewards[unvisited_indices]

print("\nVISITED VS. UNVISITED NOVELTY")
print("Visited states:", len(visited_indices))
print("Unvisited states:", len(unvisited_indices))
print("Queue entries:", filled)

print(
    "Mean novelty - visited:",
    float(visited_rewards.mean())
)
print(
    "Mean novelty - unvisited:",
    float(unvisited_rewards.mean())
)
print(
    "Median novelty - visited:",
    float(np.median(visited_rewards))
)
print(
    "Median novelty - unvisited:",
    float(np.median(unvisited_rewards))
)

print(
    "Unvisited / visited mean ratio:",
    float(
        unvisited_rewards.mean()
        / max(visited_rewards.mean(), 1e-12)
    )
)

# ============================================================
# Novelty discrimination: AUC
# ============================================================

# Compare every unvisited state against every visited state.
comparisons = (
    unvisited_rewards[:, None]
    - visited_rewards[None, :]
)

auc = (
    np.mean(comparisons > 0)
    + 0.5 * np.mean(comparisons == 0)
)

print("\nNOVELTY DISCRIMINATION")
print(f"AUC: {auc:.4f}")

print(
    "Visited reward range (10th-90th percentile):",
    np.percentile(visited_rewards, [10, 90])
)

print(
    "Unvisited reward range (10th-90th percentile):",
    np.percentile(unvisited_rewards, [10, 90])
)


# ============================================================
# Fair comparison: same reference observations, two encoders
# ============================================================

def evaluate_discrimination(encoder):
    encoder.eval()

    with torch.no_grad():
        z = torch.cat([
            encoder(batch.to(device))
            for batch in observations.split(64)
        ], dim=0)

        z = F.normalize(z, dim=1)

        # Identical reference states for both encoders.
        reference = z[visited_indices]

        distances = torch.cdist(z, reference)
        rewards = distances.topk(
            k=3, dim=1, largest=False
        ).values[:, -1].cpu().numpy()

    v = rewards[visited_indices]
    u = rewards[unvisited_indices]

    differences = u[:, None] - v[None, :]

    auc = (
        np.mean(differences > 0)
        + 0.5 * np.mean(differences == 0)
    )

    return float(auc), float(v.mean()), float(u.mean())


initial_result = evaluate_discrimination(initial_encoder)
trained_result = evaluate_discrimination(solver.proto_encoder_p1)

print("\nUNTRAINED VS TRAINED ENCODER")
print("Reference states:", len(visited_indices))

for name, result in [
    ("Untrained", initial_result),
    ("Trained", trained_result)
]:
    auc, visited_mean, unvisited_mean = result
    print(
        f"{name}: AUC={auc:.4f}, "
        f"visited={visited_mean:.6f}, "
        f"unvisited={unvisited_mean:.6f}"
    )

print(
    "AUC improvement:",
    round(trained_result[0] - initial_result[0], 4)
)

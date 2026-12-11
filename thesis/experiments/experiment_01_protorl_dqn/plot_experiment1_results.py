from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = Path("thesis/results/experiment_01_protorl_dqn/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45]

plt.rcParams.update({
    "font.size": 11,
    "figure.figsize": (7, 4.5),
})


def save_figure(name):
    for extension in ("png", "pdf"):
        path = OUTPUT_DIR / f"{name}.{extension}"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close()


def mean_std(data):
    return data.mean(axis=0), data.std(axis=0, ddof=1)


# ============================================================
# Experimental data
# Rows correspond to seeds 42, 43, 44, 45.
# ============================================================

# Exploitability: original baseline vs ProtoRL-DQN
# Columns correspond to BC dataset sizes [1, 5, 10].

bc_sizes = np.array([1, 5, 10])

baseline_exploitability = np.array([
    [4.27448296, 4.90669672, 5.03447170],
    [4.41073459, 5.42619967, 6.16690678],
    [5.60765377, 5.21562722, 3.80766329],
    [4.06338768, 4.72788578, 5.26298551],
])

protorl_exploitability = np.array([
    [4.47770711, 4.31706775, 4.70692507],
    [3.98205439, 4.30969588, 4.16400518],
    [5.26939858, 4.85759094, 4.90158322],
    [4.13428499, 4.15576681, 3.84360159],
])

# Unique visited joint states.

baseline_coverage = np.array([
    [45, 54],
    [43, 55],
    [45, 66],
    [43, 48],
])

protorl_coverage = np.array([
    [47, 67],
    [46, 56],
    [45, 60],
    [43, 61],
])

# Extended reward ablation.
# Columns correspond to [1, 5, 10, 15, 20].

bc_sizes_extended = np.array([1, 5, 10, 15, 20])

protorl_extended = np.array([
    [4.47770711, 4.31706775, 4.70692507, 4.53249733, 4.95876581],
    [3.98205347, 4.30969588, 4.16400770, 5.10920823, 4.25921012],
    [5.26939888, 4.85759094, 4.90158183, 5.16768347, 3.98844695],
    [4.13428720, 4.15576681, 3.84359843, 4.26131365, 5.09926333],
])

zero_reward_extended = np.array([
    [4.47770557, 4.31706775, 4.70692696, 4.53130713, 4.95848218],
    [3.98205384, 4.30969588, 4.16400575, 5.08695426, 4.71886270],
    [5.26939910, 4.85759094, 4.90158283, 5.16768044, 3.98846017],
    [4.13428472, 4.15576681, 3.84360150, 4.26130491, 5.09926207],
])


# ============================================================
# Figure 1: Exploitability comparison
# ============================================================

plt.figure()

for name, data in [
    ("DQN-Explore-BC", baseline_exploitability),
    ("ProtoRL-DQN", protorl_exploitability),
]:
    mean, std = mean_std(data)

    plt.errorbar(
        bc_sizes,
        mean,
        yerr=std,
        marker="o",
        capsize=4,
        linewidth=2,
        label=name,
    )

plt.xlabel("BC trajectories per player")
plt.ylabel("Exploitability (lower is better)")
plt.title("Downstream exploitability")
plt.xticks(bc_sizes)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

save_figure("exploitability_comparison")


# ============================================================
# Figure 2: Exploration coverage
# ============================================================

plt.figure()

x = np.arange(2)
width = 0.35

baseline_mean, baseline_std = mean_std(baseline_coverage)
proto_mean, proto_std = mean_std(protorl_coverage)

plt.bar(
    x - width / 2,
    baseline_mean,
    width,
    yerr=baseline_std,
    capsize=4,
    label="DQN-Explore-BC",
)

plt.bar(
    x + width / 2,
    proto_mean,
    width,
    yerr=proto_std,
    capsize=4,
    label="ProtoRL-DQN",
)

plt.xticks(x, ["Player 1", "Player 2"])
plt.ylabel("Unique joint states visited")
plt.title("Exploration coverage (600 joint states)")
plt.legend()
plt.tight_layout()

save_figure("coverage_comparison")


# ============================================================
# Figure 3: Zero-reward ablation
# ============================================================

plt.figure()

for name, data in [
    ("ProtoRL-DQN", protorl_extended),
    ("Zero-reward control", zero_reward_extended),
]:
    mean, std = mean_std(data)

    plt.errorbar(
        bc_sizes_extended,
        mean,
        yerr=std,
        marker="o",
        capsize=4,
        linewidth=2,
        label=name,
    )

plt.xlabel("BC trajectories per player")
plt.ylabel("Exploitability (lower is better)")
plt.title("Effect of the ProtoRL novelty reward")
plt.xticks(bc_sizes_extended)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

save_figure("zero_reward_ablation")


# ============================================================
# Figure 4: Novelty reward validation
# Single diagnostic run (seed 42).
# ============================================================

plt.figure(figsize=(6, 4.5))

labels = ["Visited states", "Unvisited states"]
rewards = [0.01037431, 0.01348145]

plt.bar(labels, rewards)

plt.ylabel("Mean kNN novelty reward")
plt.title("Novelty reward diagnostic")
plt.ylim(bottom=0)
plt.tight_layout()

save_figure("novelty_validation")


print("\nAll Experiment 1 figures generated successfully.")

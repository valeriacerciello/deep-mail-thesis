from pathlib import Path
import re
import matplotlib.pyplot as plt

# Read results from the completed experiment.
log_path = Path("logs/protorl_pilot_seed42.log")
output_dir = Path("thesis/results/experiment_01_protorl_dqn/pilot/plots")
output_dir.mkdir(parents=True, exist_ok=True)

log = log_path.read_text()

# ============================================================
# 1. Exploitability versus BC dataset size
# ============================================================

results = re.findall(
    r"BC trajectories per player:\s*(\d+)"
    r".*?Exploitability:\s*([0-9.eE+-]+)",
    log,
    re.DOTALL
)

if not results:
    raise ValueError("Exploitability results not found in log.")

dataset_sizes = [int(n) for n, _ in results]
exploitabilities = [float(gap) for _, gap in results]

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    dataset_sizes,
    exploitabilities,
    marker="o",
    linewidth=2,
    markersize=7
)

for n, gap in zip(dataset_sizes, exploitabilities):
    ax.annotate(
        f"{gap:.3f}",
        (n, gap),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

ax.set_xlabel("BC trajectories per player")
ax.set_ylabel("Exploitability (lower is better)")
ax.set_title("ProtoRL-based MAIL: Pilot Experiment")
ax.set_xticks(dataset_sizes)
ax.set_ylim(0, max(exploitabilities) * 1.2)
ax.grid(True, alpha=0.3)

fig.tight_layout()

for extension in ("png", "pdf"):
    fig.savefig(
        output_dir / f"exploitability.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# 2. Joint-state coverage
# ============================================================

coverage_results = re.findall(
    r"Player ([12]): (\d+)/(\d+) states "
    r"\(([\d.]+)%\), (\d+) transitions",
    log
)

if len(coverage_results) != 2:
    raise ValueError("Coverage results not found in log.")

players = []
coverage_percentages = []
coverage_labels = []

for player, visited, total, percentage, transitions in coverage_results:
    players.append(f"Player {player} explores")
    coverage_percentages.append(float(percentage))
    coverage_labels.append(f"{visited}/{total} ({percentage}%)")

fig, ax = plt.subplots(figsize=(7, 3.8))

bars = ax.barh(
    players,
    coverage_percentages,
    height=0.45
)

ax.invert_yaxis()

for bar, label in zip(bars, coverage_labels):
    ax.text(
        bar.get_width() + 1,
        bar.get_y() + bar.get_height() / 2,
        label,
        va="center"
    )

ax.set_xlabel("Joint-state coverage (%)")
ax.set_xlim(0, 100)
ax.set_title("ProtoRL-based MAIL: Exploration Coverage")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()

for extension in ("png", "pdf"):
    fig.savefig(
        output_dir / f"joint_state_coverage.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("Plots generated successfully:")
for path in sorted(output_dir.iterdir()):
    print(path)

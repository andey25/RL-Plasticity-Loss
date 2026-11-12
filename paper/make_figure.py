from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "results" / "long_combined" / "adaptation.csv")

order = ["no_reset", "hard_reset", "gradual_no_kl", "joint_kl_reset"]
labels = {
    "no_reset": "No reset",
    "hard_reset": "Hard reset",
    "gradual_no_kl": "Gradual, no KL",
    "joint_kl_reset": "Joint KL + reset",
}
colors = {
    "no_reset": "#1f77b4",
    "hard_reset": "#ff7f0e",
    "gradual_no_kl": "#2ca02c",
    "joint_kl_reset": "#d62728",
}

fig, ax = plt.subplots(figsize=(3.35, 2.15))
for method in order:
    subset = data[data.method == method]
    grouped = subset.groupby("b_training_step").mean_return.agg(["mean", "sem"]).reset_index()
    x = grouped.b_training_step.to_numpy()
    y = grouped["mean"].to_numpy()
    sem = grouped.sem.to_numpy()
    ax.plot(x, y, color=colors[method], linewidth=1.45, label=labels[method])
    ax.fill_between(x, y - sem, y + sem, color=colors[method], alpha=0.12, linewidth=0)

ax.set_xlabel("Task-B transitions", fontsize=8)
ax.set_ylabel("Deterministic return", fontsize=8)
ax.set_xlim(0, 61440)
ax.set_ylim(0, 510)
ax.tick_params(labelsize=7, length=2.5)
ax.grid(alpha=0.22, linewidth=0.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8)
fig.tight_layout(pad=0.25)
fig.savefig(Path(__file__).with_name("adaptation_mean.pdf"), bbox_inches="tight")
fig.savefig(Path(__file__).with_name("adaptation_mean.png"), dpi=240, bbox_inches="tight")
plt.close(fig)

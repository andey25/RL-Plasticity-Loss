"""Figures for the transfer diagnostic (results/transfer -> results/transfer/).

fig_branches.png : return after a task switch, for each way of starting the next task
fig_theory.png   : recovery time vs. -log p(correct action) at the switch, with the PPO-clip prediction
transfer.md      : recovery time per condition
"""
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plasticity.envs import ENVS
from run import N_ENVS, N_STEPS
from transfer import CONDITIONS, SWITCHES

CLIP = 0.2
COLORS = dict(zip(CONDITIONS, ["#2a78d6", "#eb6834", "#7f7f7f", "#1baf7a", "#e34948", "#eda100", "#6250d6", "#e87ba4"]))
LABELS = {"continue": "Continue (vanilla)", "head_reset": "Fresh action head", "scratch": "Fresh network",
          "soften_1.5": "Soften T=1.5", "soften_2": "Soften T=2", "soften_4": "Soften T=4", "soften_8": "Soften T=8",
          "head_scale_2": "Head / 2 (exact T=2)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "axes.titlesize": 11, "font.size": 9})


def curve(df, phase_steps, n_bins=20):
    edges = np.linspace(0, phase_steps, n_bins + 1)
    b = np.digitize(df.t, edges) - 1
    return pd.Series(df["return"].groupby(b).mean()).reindex(range(n_bins)).ffill().bfill().values


def main():
    rows = []
    for env in ENVS:
        phase_steps = ENVS[env][0]
        d = env.replace("/", "-")
        for seed_dir in sorted(glob.glob(f"results/transfer/{d}/*")):
            base = pd.read_csv(f"{seed_dir}/base_returns.csv")
            for k in SWITCHES:
                pre = base["return"][(base.t >= (k - 0.2) * phase_steps) & (base.t < k * phase_steps)].mean()
                files = {c: f"{seed_dir}/switch{k}_{c}.csv" for c in CONDITIONS}
                runs = {c: pd.read_csv(f) for c, f in files.items() if glob.glob(f)}
                if "scratch" not in runs:
                    continue
                floor = curve(runs["scratch"], phase_steps)[0]
                for c, df in runs.items():
                    cv = (curve(df, phase_steps) - floor) / (pre - floor + 1e-8)  # 0 = untrained, 1 = pre-switch level
                    hit = np.nonzero(cv >= 0.8)[0]
                    rows.append(dict(env=env, seed=seed_dir, switch=k, cond=c, curve=cv,
                                     recovery=(hit[0] + 1) * phase_steps / len(cv) if len(hit) else np.nan,
                                     neg_log_p=df.neg_log_p_correct.iloc[0] if len(df) else np.nan))
    r = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(ENVS), figsize=(14, 3.6))
    for ax, env in zip(axes, ENVS):
        x = np.linspace(0, 1, 21)[1:] * ENVS[env][0]
        for c in CONDITIONS:
            sub = r[(r.env == env) & (r.cond == c)]
            if len(sub):
                m = np.mean(np.stack(sub.curve.values), 0)
                ax.plot(x, m, color=COLORS[c], lw=2, label=LABELS[c])
        ax.set(title=env, xlabel="Steps after the task switch", ylabel="Normalized return (1 = before switch)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Learning the next task from vanilla PPO checkpoints (mean over seeds and switches)")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig("results/transfer/fig_branches.png", dpi=150)

    fig, axes = plt.subplots(1, len(ENVS), figsize=(14, 3.6))
    steps_per_update = N_ENVS * N_STEPS
    for ax, env in zip(axes, ENVS):
        sub = r[(r.env == env) & r.neg_log_p.notna()]
        for c in CONDITIONS:
            s = sub[sub.cond == c]
            ax.scatter(s.neg_log_p, s.recovery, s=18, color=COLORS[c], label=LABELS[c])
        g = np.linspace(0, max(sub.neg_log_p.max(), 1), 50)  # logit gap is at most -log p; the clip closes it by
        ax.plot(g, g / np.log((1 + CLIP) / (1 - CLIP)) * steps_per_update, color="#333333", ls="--", lw=1,  # log((1+e)/(1-e)) per update
                label="PPO-clip prediction")
        ax.set(title=env, xlabel="-log p(correct action) at switch", ylabel="Steps to 80% of pre-switch return")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Recovery time vs. how confidently wrong the policy is right after the switch")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig("results/transfer/fig_theory.png", dpi=150)

    table = r.groupby(["env", "cond"]).agg(recovery_mean=("recovery", "mean"), recovered=("recovery", lambda x: x.notna().mean()),
                                           neg_log_p=("neg_log_p", "mean")).reset_index()
    table["cond"] = table.cond.map(LABELS)
    with open("results/transfer/transfer.md", "w") as f:
        f.write("Steps to reach 80% of the pre-switch return (mean over seeds and switches; NaN = never within one phase), "
                "fraction of branches that recovered, and mean -log p(correct action) at the switch.\n\n")
        f.write(table.to_markdown(index=False, floatfmt=".3g") + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

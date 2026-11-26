"""Figures and summary table from results/<shift>/raw -> results/<shift>/.

fig1_problem.png : vanilla PPO loses plasticity (per-phase return drops, dormant neurons grow)
fig2_curves.png  : training return over all phases, every method
fig3_phases.png  : mean return in each phase, every method
fig4_mechanism.png : policy confidence over time; dead neurons vs. return in the next phase (vanilla)
results.md       : time-averaged return (area under the curve) over the whole run and in the last phase (mean +- s.e. over seeds)
"""
import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plasticity.envs import ENVS
from plasticity.methods import METHODS

# Fixed colors for the main methods (at most 8 per figure); secondary methods are gray.
MAIN = ["vanilla", "l2_init", "redo", "ent_05", "p3o", "reset_kl", "soften", "head_scale"]
COLORS = dict(zip(MAIN, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e87ba4", "#e34948", "#008300"]))
LABELS = {"vanilla": "Vanilla PPO", "l2_init": "L2-init", "redo": "ReDo", "ent_05": "Entropy bonus 0.05",
          "ent_10": "Entropy bonus 0.1", "p3o": "P3O", "joint_kl": "Joint KL+reset (Eq. 2)",
          "reset_kl": "Reset+KL recovery (Eq. 3)", "shrink_kl": "Reset+KL+shrink, actor & critic",
          "reset_kl_l2": "Reset+KL recovery + L2-init", "reset_kl_temp": "Reset+KL recovery, softened",
          "soften": "Soften T=2 (ours)", "soften_t1.5": "Soften T=1.5", "soften_t4": "Soften T=4",
          "head_scale": "Head / 2 (ours, exact T=2)",
          "head_scale_offset": "Head / 2, schedule offset by K/2", "head_scale_keep_adam": "Head / 2, Adam kept",
          "adam_reset": "Vanilla + periodic Adam reset",
          "head_scale_quarter": "Head / 2, every quarter task, offset"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "axes.titlesize": 11, "font.size": 9})


def load(env, method, kind, shift="actions"):
    files = sorted(glob.glob(f"results/{shift}/raw/{env.replace('/', '-')}/{method}_[0-9]*_{kind}.csv"))
    return [pd.read_csv(f) for f in files]


def binned(df, edges):
    """Mean return of episodes ending in each time bin (empty bins carry the previous value)."""
    b = np.digitize(df.t, edges) - 1
    return pd.Series(df["return"].groupby(b).mean()).reindex(range(len(edges) - 1)).ffill().bfill().values


def band(ax, x, runs, method):
    m, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else 0 * runs[0]
    ax.plot(x, m, color=COLORS.get(method, "#7f7f7f"), lw=2, label=LABELS[method])
    ax.fill_between(x, m - se, m + se, color=COLORS.get(method, "#7f7f7f"), alpha=0.2, lw=0)


def phase_lines(ax, phase_steps, n_phases):
    for k in range(1, n_phases):
        ax.axvline(k * phase_steps, color="#bbbbbb", lw=0.8, ls=":", zorder=0)


def main(methods=METHODS, shift="actions"):
    envs = list(ENVS)
    fig1, ax1 = plt.subplots(2, 4, figsize=(14, 5.5))
    fig2, ax2 = plt.subplots(2, 2, figsize=(12, 7.5))
    fig3, ax3 = plt.subplots(1, 4, figsize=(14, 3.6))
    rows = []
    for j, env in enumerate(envs):
        phase_steps, n_phases = ENVS[env]
        edges = np.linspace(0, phase_steps * n_phases, 10 * n_phases + 1)
        phases = np.arange(1, n_phases + 1)
        for method in METHODS:  # the table has every method; figures only show `methods`
            returns = load(env, method, "returns", shift)
            if not returns:
                continue
            curves = np.array([binned(r, edges) for r in returns])
            pp = curves.reshape(len(curves), n_phases, -1).mean(2)  # time-averaged return per phase
            if method in methods:
                band(ax2.flat[j], edges[1:], curves, method)
                band(ax3[j], phases, pp, method)
            auc, last = curves.mean(1), pp[:, -1]
            se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
            rows.append(dict(env=env, method=LABELS[method], seeds=len(returns),
                             whole_run=f"{auc.mean():.1f} ± {se(auc):.1f}", last_phase=f"{last.mean():.1f} ± {se(last):.1f}"))
            if method == "vanilla":
                band(ax1[0, j], phases, pp, method)
                stats = load(env, method, "stats", shift)
                n = min(len(s) for s in stats)
                band(ax1[1, j], stats[0].t[:n], np.array([s.dormant[:n].rolling(20, min_periods=1).mean() for s in stats]), method)
        ax1[0, j].set(title=env, xlabel="Phase (new action permutation)", ylabel="Mean return in phase")
        ax1[1, j].set(xlabel="Environment steps", ylabel="Dormant actor neurons (fraction)")
        phase_lines(ax1[1, j], phase_steps, n_phases)
        ax2.flat[j].set(title=env, xlabel="Environment steps", ylabel="Episode return")
        phase_lines(ax2.flat[j], phase_steps, n_phases)
        ax3[j].set(title=env, xlabel="Phase", ylabel="Mean return in phase")

    fig1.suptitle("Vanilla PPO under repeated action permutations (mean ± s.e. over seeds)")
    handles, labels = max((a.get_legend_handles_labels() for a in ax2.flat), key=lambda hl: len(hl[1]))
    fig2.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig3.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig2.suptitle("Training return; dotted lines mark task switches (mean ± s.e. over seeds)")
    fig3.suptitle("Return per phase (mean ± s.e. over seeds)")
    fig1.tight_layout()
    fig2.tight_layout(rect=(0, 0.07, 1, 1))
    fig3.tight_layout(rect=(0, 0.16, 1, 1))
    for name, fig in [("fig1_problem", fig1), ("fig2_curves", fig2), ("fig3_phases", fig3)]:
        fig.savefig(f"results/{shift}/{name}.png", dpi=150)
    table = pd.DataFrame(rows)
    with open(f"results/{shift}/results.md", "w") as f:
        f.write("Time-averaged return (area under the training curve, 10 bins per phase) over the whole run and in the last phase (mean ± s.e. over seeds).\n\n")
        f.write(table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))


def mechanism(shift="actions", methods=("vanilla", "l2_init", "redo", "ent_05", "p3o", "soften", "head_scale")):
    fig, ax = plt.subplots(2, len(ENVS), figsize=(14, 6.5))
    for j, env in enumerate(ENVS):
        phase_steps, n_phases = ENVS[env]
        for method in methods:
            stats = load(env, method, "stats", shift)
            n = min(len(s) for s in stats)
            band(ax[0, j], stats[0].t[:n], np.array([s.max_prob[:n].rolling(10, min_periods=1).mean() for s in stats]), method)
        xs, ys = [], []
        edges = np.linspace(0, phase_steps * n_phases, 10 * n_phases + 1)
        for s, r in zip(load(env, "vanilla", "stats", shift), load(env, "vanilla", "returns", shift)):
            pp = binned(r, edges).reshape(n_phases, -1).mean(1)  # time-averaged return per phase
            for k in range(1, n_phases):
                xs.append(s.dormant[(s.t > k * phase_steps - phase_steps / 10) & (s.t <= k * phase_steps)].mean())
                ys.append(pp[k])
        ax[1, j].scatter(xs, ys, s=12, color=COLORS["vanilla"])
        rho = pd.Series(xs).rank().corr(pd.Series(ys).rank())
        ax[0, j].set(title=env, xlabel="Environment steps", ylabel="Mean max action probability")
        ax[1, j].set(xlabel="Dead actor neurons at end of phase (vanilla)", ylabel="Mean return in next phase",
                     title=f"rank correlation {rho:+.2f}")
        phase_lines(ax[0, j], phase_steps, n_phases)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"results/{shift}/fig4_mechanism.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--shift", default="actions")
    a = ap.parse_args()
    main(a.methods, a.shift)
    mechanism(a.shift)

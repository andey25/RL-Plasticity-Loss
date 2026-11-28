"""Figures and summary table from results/<shift>/raw -> results/<shift>/.

fig1_problem.png : vanilla PPO loses plasticity (per-phase return drops, dormant neurons grow)
fig2_curves.png  : training return over all phases, every method
fig3_phases.png  : mean return in each phase, every method
fig4_mechanism.png : policy confidence over time; dead neurons vs. return in the next phase (vanilla)
fig5_eval.png    : greedy evaluation return at the end of each task, every method
results.md       : time-averaged training return (area under the curve) over the whole run and in the last phase, and
                   greedy evaluation return at the end of each task (averaged over tasks, and the last task); mean +- s.e. over seeds

python plot.py --shift actions --methods ...   # the figures and table above for one shift
python plot.py --paper                         # the training-curve figures used in the report -> paper/figures/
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
EXTRA = ["#8c564b", "#17becf", "#bcbd22", "#444444"]  # secondary methods, when a figure shows several of them
SHIFT_TEXT = {"actions": "repeated action permutations", "obs": "repeated observation permutations",
              "none": "a fixed task (no task switches)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "axes.titlesize": 11, "font.size": 9})


def load(env, method, kind, shift="actions"):
    files = sorted(glob.glob(f"results/{shift}/raw/{env.replace('/', '-')}/{method}_[0-9]*_{kind}.csv"))
    return [pd.read_csv(f) for f in files]


def binned(df, edges):
    """Mean return of episodes ending in each time bin (empty bins carry the previous value)."""
    b = np.digitize(df.t, edges) - 1
    return pd.Series(df["return"].groupby(b).mean()).reindex(range(len(edges) - 1)).ffill().bfill().values


def band(ax, x, runs, method, color=None):
    color = color or COLORS.get(method, "#7f7f7f")
    m, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else 0 * runs[0]
    ax.plot(x, m, color=color, lw=2, label=LABELS[method])
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.2, lw=0)


def palette(methods):
    """Main methods keep their fixed colors; the others get the EXTRA colors in order."""
    extra = iter(EXTRA)
    return {m: COLORS[m] if m in COLORS else next(extra) for m in methods}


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
            row = dict(env=env, method=LABELS[method], seeds=len(returns),
                       whole_run=f"{auc.mean():.1f} ± {se(auc):.1f}", last_phase=f"{last.mean():.1f} ± {se(last):.1f}")
            evals = load(env, method, "eval", shift)
            if evals:
                ev = np.array([e.eval_return.values for e in evals])  # seeds x tasks
                row.update(eval_seeds=len(evals), eval_mean=f"{ev.mean(1).mean():.1f} ± {se(ev.mean(1)):.1f}",
                           eval_last=f"{ev[:, -1].mean():.1f} ± {se(ev[:, -1]):.1f}")
            rows.append(row)
            if method == "vanilla":
                band(ax1[0, j], phases, pp, method)
                stats = load(env, method, "stats", shift)
                n = min(len(s) for s in stats)
                band(ax1[1, j], stats[0].t[:n], np.array([s.dormant[:n].rolling(20, min_periods=1).mean() for s in stats]), method)
        ax1[0, j].set(title=env, xlabel="Phase", ylabel="Mean return in phase")
        ax1[1, j].set(xlabel="Environment steps", ylabel="Dormant actor neurons (fraction)")
        ax2.flat[j].set(title=env, xlabel="Environment steps", ylabel="Episode return")
        if shift != "none":
            phase_lines(ax1[1, j], phase_steps, n_phases)
            phase_lines(ax2.flat[j], phase_steps, n_phases)
        ax3[j].set(title=env, xlabel="Phase", ylabel="Mean return in phase")

    fig1.suptitle(f"Vanilla PPO under {SHIFT_TEXT[shift]} (mean ± s.e. over seeds)")
    handles, labels = max((a.get_legend_handles_labels() for a in ax2.flat), key=lambda hl: len(hl[1]))
    fig2.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig3.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig2.suptitle(curve_title(shift))
    fig3.suptitle("Return per phase (mean ± s.e. over seeds)")
    fig1.tight_layout()
    fig2.tight_layout(rect=(0, 0.07, 1, 1))
    fig3.tight_layout(rect=(0, 0.16, 1, 1))
    for name, fig in [("fig1_problem", fig1), ("fig2_curves", fig2), ("fig3_phases", fig3)]:
        fig.savefig(f"results/{shift}/{name}.png", dpi=150)
    table = pd.DataFrame(rows)
    with open(f"results/{shift}/results.md", "w") as f:
        f.write("Time-averaged training return (area under the training curve, 10 bins per phase) over the whole run and in the last phase. "
                "eval_mean / eval_last: greedy evaluation return (10 episodes) at the end of each task, averaged over tasks / in the last task. "
                "Mean ± s.e. over seeds.\n\n")
        f.write(table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))


def curve_title(shift):
    if shift == "none":
        return "Training return on a fixed task (mean ± s.e. over seeds)"
    return f"Training return under {SHIFT_TEXT[shift]}; dotted lines mark task switches (mean ± s.e. over seeds)"


def curves(shift, methods, out, envs=tuple(ENVS)):
    """Training return over the whole run for the given methods and envs (one panel per env)."""
    rows, cols = (2, 2) if len(envs) == 4 else (1, len(envs))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.75 * rows + 0.6))
    colors = palette(methods)
    for ax, env in zip(np.atleast_1d(axes).flat, envs):
        phase_steps, n_phases = ENVS[env]
        edges = np.linspace(0, phase_steps * n_phases, 10 * n_phases + 1)
        for method in methods:
            returns = load(env, method, "returns", shift)
            if returns:
                band(ax, edges[1:], np.array([binned(r, edges) for r in returns]), method, colors[method])
        ax.set(title=env, xlabel="Environment steps", ylabel="Episode return")
        if shift != "none":
            phase_lines(ax, phase_steps, n_phases)
    handles, labels = max((a.get_legend_handles_labels() for a in np.atleast_1d(axes).flat), key=lambda hl: len(hl[1]))
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)) if rows == 1 else 3, frameon=False)
    fig.suptitle(curve_title(shift))
    fig.tight_layout(rect=(0, 0.13 if rows == 1 else 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def evaluation(shift, methods):
    """Greedy evaluation return at the end of each task (mean ± s.e. over seeds)."""
    fig, ax = plt.subplots(1, len(ENVS), figsize=(14, 3.6))
    colors = palette(methods)
    for j, env in enumerate(ENVS):
        for method in methods:
            evals = load(env, method, "eval", shift)
            if evals:
                ev = np.array([e.eval_return.values for e in evals])
                band(ax[j], np.arange(1, ev.shape[1] + 1), ev, method, colors[method])
        ax[j].set(title=env, xlabel="Task" if shift != "none" else "Phase", ylabel="Greedy eval return at end of task")
    handles, labels = max((a.get_legend_handles_labels() for a in ax), key=lambda hl: len(hl[1]))
    if not labels:
        return plt.close(fig)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Greedy evaluation return at the end of each task (10 episodes; mean ± s.e. over seeds)")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(f"results/{shift}/fig5_eval.png", dpi=150)
    plt.close(fig)


MAIN_TABLE = ["vanilla", "l2_init", "redo", "ent_05", "p3o", "reset_kl", "soften", "head_scale"]
PAPER_CURVES = [  # (shift, methods, file, envs): one figure per results table in the report
    ("actions", MAIN_TABLE, "curves_actions.png", tuple(ENVS)),
    ("actions", ["vanilla", "redo", "l2_init", "joint_kl", "reset_kl", "shrink_kl", "reset_kl_l2", "reset_kl_temp"],
     "curves_resets.png", tuple(ENVS)),
    ("obs", MAIN_TABLE, "curves_obs.png", tuple(ENVS)),
    ("actions", ["vanilla", "adam_reset", "head_scale_keep_adam", "head_scale_offset", "head_scale_quarter", "head_scale"],
     "curves_controls.png", ("CartPole-v1", "LunarLander-v3")),
    ("none", MAIN_TABLE, "curves_none.png", tuple(ENVS)),
]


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
    ap.add_argument("--paper", action="store_true", help="only make the report's training-curve figures")
    a = ap.parse_args()
    if a.paper:
        for shift, methods, name, envs in PAPER_CURVES:
            curves(shift, methods, f"paper/figures/{name}", envs)
    else:
        main(a.methods, a.shift)
        mechanism(a.shift)
        evaluation(shift=a.shift, methods=[m for m in MAIN_TABLE if m in a.methods])

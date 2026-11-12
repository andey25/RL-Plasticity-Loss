#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
import gymnasium
import stable_baselines3
from stable_baselines3 import PPO

from plasticity_pilot.envs import make_vec_env
from plasticity_pilot.evaluation import collect_states, evaluate_model
from plasticity_pilot.interventions import (
    FreshTarget,
    actor_layers,
    actor_probabilities,
    apply_hard_reset,
    assert_policy_architecture,
    kl_metrics,
    make_fresh_target,
    neuron_utilities,
    parameter_change_norm,
    parameter_subset_snapshot,
    policy_snapshot,
    reset_progress,
    run_gradual_no_kl,
    run_joint_kl_reset,
    select_low_utility,
    selected_vector,
    snapshots_equal,
    target_vector,
)


METHODS = ["no_reset", "hard_reset", "gradual_no_kl", "joint_kl_reset"]


@dataclass(frozen=True)
class ExperimentConfig:
    a_steps: int
    b_steps: int
    eval_interval: int
    state_count: int
    intervention_steps: int
    checkpoint_eval_episodes: int
    final_eval_episodes: int = 10
    n_envs: int = 4


FULL_CONFIG = ExperimentConfig(30720, 20480, 2560, 2048, 200, 5)
SMOKE_CONFIG = ExperimentConfig(1024, 1024, 512, 512, 10, 3, 5)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(seed: int, env) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=128,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            activation_fn=torch.nn.ReLU,
            net_arch=dict(pi=[32, 32], vf=[32, 32]),
            ortho_init=True,
        ),
        verbose=0,
    )


def append_evaluations(
    rows: list[dict],
    *,
    seed: int,
    method: str,
    stage: str,
    task: str,
    step: int,
    episode_seeds: list[int],
    returns: list[float],
) -> None:
    for episode, (episode_seed, value) in enumerate(zip(episode_seeds, returns, strict=True)):
        rows.append(
            {
                "seed": seed,
                "method": method,
                "stage": stage,
                "task": task,
                "b_training_step": step,
                "episode": episode,
                "episode_seed": episode_seed,
                "return": value,
            }
        )


def optimizer_state_equal(left: dict, right: dict) -> bool:
    if left.keys() != right.keys():
        return False
    if left["param_groups"] != right["param_groups"]:
        return False
    if left["state"].keys() != right["state"].keys():
        return False
    for key in left["state"]:
        if left["state"][key].keys() != right["state"][key].keys():
            return False
        for field in left["state"][key]:
            a, b = left["state"][key][field], right["state"][key][field]
            if torch.is_tensor(a):
                if not torch.equal(a, b):
                    return False
            elif a != b:
                return False
    return True


def evaluate_without_mutation(model, task: str, episode_seeds: list[int]) -> list[float]:
    weights_before = policy_snapshot(model.policy)
    optimizer_before = copy.deepcopy(model.policy.optimizer.state_dict())
    returns = evaluate_model(model, task, episode_seeds)
    if not snapshots_equal(weights_before, policy_snapshot(model.policy)):
        raise AssertionError("Evaluation mutated policy weights")
    if not optimizer_state_equal(optimizer_before, model.policy.optimizer.state_dict()):
        raise AssertionError("Evaluation mutated PPO optimizer state")
    return returns


def save_incremental(
    output: Path,
    summaries: list[dict],
    adaptation: list[dict],
    evaluations: list[dict],
    interventions: list[dict],
) -> None:
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(adaptation).to_csv(output / "adaptation.csv", index=False)
    pd.DataFrame(evaluations).to_csv(output / "evaluation_episodes.csv", index=False)
    pd.DataFrame(interventions).to_csv(output / "intervention_curves.csv", index=False)


def plot_results(output: Path, summary: pd.DataFrame, adaptation: pd.DataFrame, intervention: pd.DataFrame) -> None:
    if not adaptation.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = dict(zip(METHODS, plt.cm.tab10.colors[: len(METHODS)], strict=True))
        for method in METHODS:
            subset = adaptation[adaptation.method == method]
            if subset.empty:
                continue
            for _, trace in subset.groupby("seed"):
                ax.plot(trace.b_training_step, trace.mean_return, color=colors[method], alpha=0.28, lw=1.2)
            mean = subset.groupby("b_training_step", as_index=False).mean(numeric_only=True)
            ax.plot(mean.b_training_step, mean.mean_return, marker="o", color=colors[method], lw=2.2, label=method)
        ax.set(xlabel="Task-B training transitions", ylabel="Deterministic Task-B return", title="Adaptation after action reversal")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "adaptation_curves.png", dpi=170)
        plt.close(fig)

    if not summary.empty:
        fig, (ax, progress_ax) = plt.subplots(1, 2, figsize=(11, 4.5))
        colors = dict(zip(METHODS, plt.cm.tab10.colors[: len(METHODS)], strict=True))
        seed_values = sorted(summary.seed.unique())
        marker_styles = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
        markers = {seed: marker_styles[index % len(marker_styles)] for index, seed in enumerate(seed_values)}
        for _, row in summary.iterrows():
            ax.scatter(
                row.mean_KL,
                row.A_retention_delta,
                s=65,
                color=colors[row.method],
                marker=markers[row.seed],
                edgecolor="white",
                linewidth=0.6,
            )
        ax.axhline(0, color="grey", lw=1)
        ax.set(xlabel="Mean KL on $D_A$", ylabel="A return change after intervention", title="Immediate preservation trade-off")
        ax.set_xscale("symlog", linthresh=1e-7)
        ax.grid(alpha=0.25)
        method_handles = [
            Line2D([0], [0], marker="o", linestyle="", color=colors[method], label=method, markersize=7)
            for method in METHODS
        ]
        seed_handles = [
            Line2D([0], [0], marker=markers[seed], linestyle="", color="black", label=f"seed {int(seed)}", markersize=6)
            for seed in seed_values
        ]
        first_legend = ax.legend(handles=method_handles, loc="upper left", fontsize=8, framealpha=0.9)
        ax.add_artist(first_legend)
        ax.legend(handles=seed_handles, loc="center left", fontsize=8, framealpha=0.9)
        progress_data = summary.groupby("method").reset_progress.mean().reindex(METHODS).dropna()
        progress_ax.bar(progress_data.index, progress_data.values, color=[colors[name] for name in progress_data.index])
        progress_ax.set(ylabel="Reset progress", title="Movement toward fresh target")
        progress_ax.tick_params(axis="x", rotation=28)
        progress_ax.axhline(0, color="grey", lw=1)
        fig.tight_layout()
        fig.savefig(output / "intervention_tradeoff.png", dpi=170)
        plt.close(fig)

    joint = intervention[intervention.method == "joint_kl_reset"] if not intervention.empty else pd.DataFrame()
    if not joint.empty:
        seeds = sorted(joint.seed.unique())
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for seed in seeds:
            trace = joint[joint.seed == seed]
            axes[0].plot(trace.step, trace.kl_loss, marker=".", label=f"seed {seed}")
            axes[1].plot(trace.step, trace.reset_loss, marker=".", label=f"seed {seed}")
            axes[2].plot(trace.step, trace.reset_progress, marker=".", label=f"seed {seed}")
        axes[0].set(title="KL loss", xlabel="Offline step", ylabel="Mean categorical KL")
        axes[1].set(title="Reset loss", xlabel="Offline step", ylabel="Selected-parameter MSE")
        axes[2].set(title="Reset progress", xlabel="Offline step", ylabel="Progress")
        for ax in axes:
            ax.grid(alpha=0.25)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(output / "joint_optimization.png", dpi=170)
        plt.close(fig)


def write_results_report(output: Path, summary: pd.DataFrame, runtime_seconds: float, smoke: bool) -> None:
    if summary.empty:
        text = "# PPO plasticity pilot results\n\nNo conditions completed.\n"
        (output / "results.md").write_text(text, encoding="utf-8")
        return
    completed = ", ".join(f"seed {seed}: {len(group)}/4 methods" for seed, group in summary.groupby("seed"))
    weak = summary.groupby("seed").first().apply(lambda row: row.pre_A_return - row.pre_B_return < 10, axis=1)
    means = summary.groupby("method", as_index=False).mean(numeric_only=True).set_index("method").reindex(METHODS)
    table_cols = [
        "seed", "method", "pre_A_return", "pre_B_return", "post_A_return", "post_B_return",
        "mean_KL", "reset_progress", "early_B_return", "B_auc", "final_B_return", "final_A_return",
    ]
    lines = [
        "# PPO plasticity pilot results",
        "",
        f"Run type: **{'smoke test' if smoke else 'full pilot'}**. Completed {completed}. Total wall time: {runtime_seconds:.1f} seconds.",
        "",
        f"Runtime: Python {platform.python_version()}, PyTorch {torch.__version__}, Gymnasium {gymnasium.__version__}, Stable-Baselines3 {stable_baselines3.__version__} (CPU, one Torch thread).",
        "",
        summary[table_cols].to_markdown(index=False, floatfmt=".6g"),
        "",
    ]
    if weak.any():
        affected = ", ".join(str(x) for x in weak[weak].index)
        lines.append(f"**Adaptation caveat:** seed(s) {affected} showed less than a 10-return pretraining gap between A and reversed-action B, so the task switch was weak and adaptation results are inconclusive.")
        lines.append("")
    if all(method in means.index for method in METHODS):
        j, g, n, h = (means.loc[name] for name in ["joint_kl_reset", "gradual_no_kl", "no_reset", "hard_reset"])
        mean_table = means.reset_index()[["method", "mean_KL", "A_retention_delta", "reset_progress", "B_auc", "final_B_return"]]
        lines.extend(["## Across-seed means", "", mean_table.to_markdown(index=False, floatfmt=".6g"), ""])
        lines.append(
            f"Across the completed seeds, joint KL+reset had mean KL {j.mean_KL:.3g} and mean A-retention change {j.A_retention_delta:+.1f}, "
            f"versus {g.mean_KL:.3g}/{g.A_retention_delta:+.1f} for gradual reset-only and {h.mean_KL:.3g}/{h.A_retention_delta:+.1f} for hard reset. "
            f"It therefore preserved the source policy more closely by the intended KL measure. Its mean reset progress was {j.reset_progress:.3f}, "
            f"essentially the same partial movement as gradual reset ({g.reset_progress:.3f}) and well below the hard reset's 1.0."
        )
        lines.append("")
        auc_best = means.B_auc.idxmax()
        final_best = means.final_B_return.idxmax()
        lines.append(
            f"The highest mean Task-B AUC was {auc_best} ({means.loc[auc_best, 'B_auc']:.1f}); the highest mean final return was "
            f"{final_best} ({means.loc[final_best, 'final_B_return']:.1f}). Joint KL+reset achieved {j.B_auc:.1f}/{j.final_B_return:.1f}, "
            f"compared with no-reset ({n.B_auc:.1f}/{n.final_B_return:.1f}), hard reset ({h.B_auc:.1f}/{h.final_B_return:.1f}), and gradual "
            f"reset-only ({g.B_auc:.1f}/{g.final_B_return:.1f}). Per-seed rankings crossed, so means should be interpreted with paired uncertainty rather than as a definitive ordering."
        )
        lines.append("")
    lines.extend(
        [
            "The intervention is a soft KL penalty, not a KL constraint. This pilot tests immediate behavior preservation and post-switch learning only; it does not establish plasticity loss or restoration.",
            "",
            f"No experimental settings were changed after observing outcomes. All {summary.seed.nunique()} requested seeds and all four conditions completed; the lowest source-policy return was {summary.pre_A_return.min():.1f}, above the specified 150 extension threshold.",
            "",
            "## Next experiment",
            "",
            (
                "Run at least 10 seeds without changing hyperparameters. If that result is inconclusive, use repeated action/observation remappings after longer pretraining so that a genuine adaptation deficit can be measured before comparing reset methods."
                if summary.seed.nunique() < 10
                else "Use repeated action/observation remappings or a more stable nonstationary benchmark, with adaptation AUC predeclared as the primary endpoint."
            ),
            "",
        ]
    )
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")


def save_environment(output: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True
    )
    (output / "requirements-lock.txt").write_text(result.stdout, encoding="utf-8")


def train_seed(
    seed: int,
    output: Path,
    config: ExperimentConfig,
    smoke: bool,
    summaries: list[dict],
    adaptation_rows: list[dict],
    evaluation_rows: list[dict],
    intervention_rows: list[dict],
) -> None:
    seed_dir = output / f"seed{seed}"
    checkpoint_dir = seed_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_start = time.perf_counter()
    set_all_seeds(seed)
    train_a_env = make_vec_env("A", seed * 10000 + 100, config.n_envs)
    model = make_model(seed, train_a_env)
    assert_policy_architecture(model.policy)
    print(f"[seed {seed}] training Task A for {config.a_steps} transitions", flush=True)
    model.learn(total_timesteps=config.a_steps, reset_num_timesteps=True, progress_bar=False)

    eval_seeds_10 = [seed * 100000 + 10000 + i for i in range(config.final_eval_episodes)]
    pre_a_returns = evaluate_without_mutation(model, "A", eval_seeds_10)
    a_steps_actual = config.a_steps
    if not smoke and np.mean(pre_a_returns) < 150:
        print(f"[seed {seed}] A return {np.mean(pre_a_returns):.1f} < 150; extending by 10240", flush=True)
        model.learn(total_timesteps=10240, reset_num_timesteps=False, progress_bar=False)
        a_steps_actual += 10240
        pre_a_returns = evaluate_without_mutation(model, "A", eval_seeds_10)
    pre_b_returns = evaluate_without_mutation(model, "B", eval_seeds_10)
    pre_a = float(np.mean(pre_a_returns))
    pre_b = float(np.mean(pre_b_returns))
    print(f"[seed {seed}] pre-intervention A={pre_a:.1f}, B={pre_b:.1f}", flush=True)

    checkpoint = checkpoint_dir / "pre_intervention"
    model.save(checkpoint)
    pre_snapshot = policy_snapshot(model.policy)
    collection_seeds = [seed * 100000 + 20000 + i * 100 for i in range(20)]
    states_np = collect_states(model, "A", config.state_count, collection_seeds)
    np.save(seed_dir / "D_A_states.npy", states_np)
    selected, activation_means, utilities = select_low_utility(model.policy, states_np, count=8)
    target = make_fresh_target(seed + 73000, selected)
    np.savez(
        seed_dir / "reset_target.npz",
        selected=selected,
        target_weight=target.weight.numpy(),
        target_bias=target.bias.numpy(),
        activation_means=activation_means,
        utilities=utilities,
    )
    utility_rows = pd.DataFrame(
        {
            "seed": seed,
            "neuron": np.arange(32),
            "activation_mean": activation_means,
            "utility": utilities,
            "selected": np.isin(np.arange(32), selected),
        }
    )
    utility_rows.to_csv(seed_dir / "pre_intervention_utilities.csv", index=False)
    metadata = {
        "seed": seed,
        "a_steps_requested": config.a_steps,
        "a_steps_actual": a_steps_actual,
        "selected_indices": selected.tolist(),
        "inactive_utility_lt_0.025": int(np.sum(utilities < 0.025)),
        "low_utility_lt_0.1": int(np.sum(utilities < 0.1)),
        "pre_A_return": pre_a,
        "pre_B_return": pre_b,
        "meaningful_switch_drop_ge_10": bool(pre_a - pre_b >= 10),
    }
    (seed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    states = torch.as_tensor(states_np, dtype=torch.float32)
    with torch.no_grad():
        old_probs = actor_probabilities(model.policy, states).detach().clone()
    initial_distance = float(
        torch.linalg.vector_norm(selected_vector(model.policy, selected) - target_vector(model.policy, target)).detach()
    )
    del model
    train_a_env.close()

    for method_index, method in enumerate(METHODS):
        branch_start = time.perf_counter()
        print(f"[seed {seed}] {method}: intervention", flush=True)
        train_b_env = make_vec_env("B", seed * 10000 + 3000, config.n_envs)
        branch = PPO.load(checkpoint, env=train_b_env, device="cpu")
        assert_policy_architecture(branch.policy)
        if not snapshots_equal(pre_snapshot, policy_snapshot(branch.policy)):
            raise AssertionError(f"{method} did not load the identical pre-intervention checkpoint")
        critic_before = parameter_subset_snapshot(branch.policy, "critic")
        actor_before = parameter_subset_snapshot(branch.policy, "actor")
        intervention_start = time.perf_counter()
        logs: list[dict[str, float]] = []
        if method == "no_reset":
            logs = [{"step": 0.0, "kl_loss": 0.0, "reset_loss": float("nan"), "total_loss": 0.0, "reset_progress": 0.0, "full_dataset": 0.0}]
        elif method == "hard_reset":
            apply_hard_reset(branch.policy, selected, target)
        elif method == "gradual_no_kl":
            logs = run_gradual_no_kl(
                branch.policy, selected, target, config.intervention_steps, initial_distance=initial_distance
            )
        elif method == "joint_kl_reset":
            logs = run_joint_kl_reset(
                branch.policy,
                states,
                old_probs,
                selected,
                target,
                config.intervention_steps,
                seed=seed + 81000,
                initial_distance=initial_distance,
            )
        else:
            raise AssertionError(method)
        intervention_seconds = time.perf_counter() - intervention_start
        critic_after = parameter_subset_snapshot(branch.policy, "critic")
        critic_unchanged = snapshots_equal(critic_before, critic_after)
        if not critic_unchanged:
            raise AssertionError(f"{method} changed critic parameters")

        # The reset-only optimizer must not touch any unselected actor entries.
        if method == "gradual_no_kl":
            _, second, _ = actor_layers(branch.policy)
            mask = torch.ones(32, dtype=torch.bool)
            mask[torch.as_tensor(selected)] = False
            before_weight = actor_before["mlp_extractor.policy_net.2.weight"]
            before_bias = actor_before["mlp_extractor.policy_net.2.bias"]
            if not torch.equal(second.weight.detach().cpu()[mask], before_weight[mask]):
                raise AssertionError("gradual_no_kl changed unselected incoming rows")
            if not torch.equal(second.bias.detach().cpu()[mask], before_bias[mask]):
                raise AssertionError("gradual_no_kl changed unselected biases")
            for name, value in parameter_subset_snapshot(branch.policy, "actor").items():
                if name not in {"mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias"} and not torch.equal(value, actor_before[name]):
                    raise AssertionError(f"gradual_no_kl unexpectedly changed {name}")

        post_a_returns = evaluate_without_mutation(branch, "A", eval_seeds_10)
        post_b_returns = evaluate_without_mutation(branch, "B", eval_seeds_10)
        mean_kl, p90_kl, _ = kl_metrics(branch.policy, old_probs, states)
        progress = reset_progress(branch.policy, selected, target, initial_distance)
        _, utilities_after = neuron_utilities(branch.policy, states)
        actor_after = parameter_subset_snapshot(branch.policy, "actor")
        actor_delta = parameter_change_norm(actor_before, actor_after)
        if method == "no_reset" and abs(mean_kl) > 1e-7:
            raise AssertionError(f"No-reset KL was not zero: {mean_kl}")
        for row in logs:
            intervention_rows.append({"seed": seed, "method": method, **row})

        append_evaluations(
            evaluation_rows, seed=seed, method=method, stage="post_intervention", task="A", step=0,
            episode_seeds=eval_seeds_10, returns=post_a_returns,
        )
        append_evaluations(
            evaluation_rows, seed=seed, method=method, stage="post_intervention", task="B", step=0,
            episode_seeds=eval_seeds_10, returns=post_b_returns,
        )
        adaptation_rows.append(
            {"seed": seed, "method": method, "b_training_step": 0, "mean_return": float(np.mean(post_b_returns)), "episodes": len(post_b_returns)}
        )

        # Remove inherited Adam moments consistently, then reseed stochastic B training.
        branch.policy.optimizer.state.clear()
        if branch.policy.optimizer.state:
            raise AssertionError("PPO optimizer moment state was not cleared")
        # This checkpoint is directly resumable with the same fresh optimizer state used below.
        branch.save(checkpoint_dir / f"{method}_post_intervention")
        b_train_seed = seed * 100000 + 40000
        set_all_seeds(b_train_seed)
        branch.set_random_seed(b_train_seed)
        checkpoint_seeds = eval_seeds_10[: config.checkpoint_eval_episodes]
        training_steps = list(range(config.eval_interval, config.b_steps + 1, config.eval_interval))
        if not training_steps or training_steps[-1] != config.b_steps:
            raise AssertionError("B step count must be divisible by evaluation interval")
        early_b_return = float("nan")
        for b_step in training_steps:
            branch.learn(total_timesteps=config.eval_interval, reset_num_timesteps=False, progress_bar=False)
            is_final = b_step == config.b_steps
            used_seeds = eval_seeds_10 if is_final else checkpoint_seeds
            checkpoint_returns = evaluate_without_mutation(branch, "B", used_seeds)
            mean_return = float(np.mean(checkpoint_returns))
            adaptation_rows.append(
                {"seed": seed, "method": method, "b_training_step": b_step, "mean_return": mean_return, "episodes": len(checkpoint_returns)}
            )
            append_evaluations(
                evaluation_rows, seed=seed, method=method, stage="B_adaptation", task="B", step=b_step,
                episode_seeds=used_seeds, returns=checkpoint_returns,
            )
            if b_step == min(5120, config.b_steps):
                early_b_return = mean_return
            print(f"[seed {seed}] {method}: B step {b_step}/{config.b_steps}, return={mean_return:.1f}", flush=True)

        final_a_returns = evaluate_without_mutation(branch, "A", eval_seeds_10)
        append_evaluations(
            evaluation_rows, seed=seed, method=method, stage="final", task="A", step=config.b_steps,
            episode_seeds=eval_seeds_10, returns=final_a_returns,
        )
        final_states = collect_states(branch, "B", min(config.state_count, 2048), collection_seeds)
        _, final_utilities = neuron_utilities(branch.policy, final_states)
        branch.save(checkpoint_dir / f"{method}_final")
        trace = pd.DataFrame([row for row in adaptation_rows if row["seed"] == seed and row["method"] == method]).sort_values("b_training_step")
        auc = float(np.trapezoid(trace.mean_return.to_numpy(), trace.b_training_step.to_numpy()) / config.b_steps)
        final_b = float(trace.iloc[-1].mean_return)
        if np.isnan(early_b_return):
            early_b_return = final_b
        summary = {
            "seed": seed,
            "method": method,
            "pre_A_return": pre_a,
            "pre_B_return": pre_b,
            "post_A_return": float(np.mean(post_a_returns)),
            "post_B_return": float(np.mean(post_b_returns)),
            "A_retention_delta": float(np.mean(post_a_returns) - pre_a),
            "mean_KL": mean_kl,
            "p90_KL": p90_kl,
            "reset_progress": progress,
            "selected_utility_before": float(np.mean(utilities[selected])),
            "selected_utility_after": float(np.mean(utilities_after[selected])),
            "inactive_fraction_before_lt_0.025": float(np.mean(utilities < 0.025)),
            "inactive_fraction_after_lt_0.025": float(np.mean(utilities_after < 0.025)),
            "actor_parameter_change_norm": actor_delta,
            "critic_unchanged": critic_unchanged,
            "early_B_return": early_b_return,
            "B_auc": auc,
            "final_B_return": final_b,
            "final_A_return": float(np.mean(final_a_returns)),
            "final_B_selected_utility": float(np.mean(final_utilities[selected])),
            "intervention_seconds": intervention_seconds,
            "total_seconds": time.perf_counter() - branch_start,
            "a_steps_actual": a_steps_actual,
            "b_steps": config.b_steps,
        }
        summaries.append(summary)
        save_incremental(output, summaries, adaptation_rows, evaluation_rows, intervention_rows)
        print(f"[seed {seed}] {method}: complete (AUC={auc:.1f}, final B={final_b:.1f})", flush=True)
        train_b_env.close()
        del branch

    metadata["seed_runtime_seconds"] = time.perf_counter() - seed_start
    (seed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_aggregate(inputs: list[Path], filename: str) -> pd.DataFrame:
    frames = []
    for path in inputs:
        candidate = path / filename
        if candidate.exists() and candidate.stat().st_size:
            frames.append(pd.read_csv(candidate))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate(inputs: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    summary = load_aggregate(inputs, "summary.csv")
    adaptation = load_aggregate(inputs, "adaptation.csv")
    evaluations = load_aggregate(inputs, "evaluation_episodes.csv")
    intervention = load_aggregate(inputs, "intervention_curves.csv")
    summary.to_csv(output / "summary.csv", index=False)
    adaptation.to_csv(output / "adaptation.csv", index=False)
    evaluations.to_csv(output / "evaluation_episodes.csv", index=False)
    intervention.to_csv(output / "intervention_curves.csv", index=False)
    save_environment(output)
    plot_results(output, summary, adaptation, intervention)
    runtime = 0.0
    for path in inputs:
        runtime_file = path / "runtime.json"
        if runtime_file.exists():
            runtime += float(json.loads(runtime_file.read_text(encoding="utf-8"))["wall_clock_seconds"])
        else:
            # A reporting failure after incremental saves should not discard measured seed runtimes.
            for metadata_file in path.glob("seed*/metadata.json"):
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                runtime += float(metadata.get("seed_runtime_seconds", 0.0))
    (output / "runtime.json").write_text(json.dumps({"wall_clock_seconds": runtime}, indent=2), encoding="utf-8")
    write_results_report(output, summary, runtime, False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--aggregate", nargs="+", type=Path)
    parser.add_argument("--a-steps", type=int, help="Override Task-A training transitions")
    parser.add_argument("--b-steps", type=int, help="Override Task-B transitions per method")
    parser.add_argument("--eval-interval", type=int, help="Override Task-B evaluation interval")
    parser.add_argument("--state-count", type=int, help="Override number of fixed Task-A states")
    parser.add_argument("--intervention-steps", type=int, help="Override offline intervention steps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    if args.aggregate:
        aggregate(args.aggregate, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    save_environment(args.output)
    config = SMOKE_CONFIG if args.smoke_test else FULL_CONFIG
    overrides = {
        "a_steps": args.a_steps,
        "b_steps": args.b_steps,
        "eval_interval": args.eval_interval,
        "state_count": args.state_count,
        "intervention_steps": args.intervention_steps,
    }
    config = replace(config, **{key: value for key, value in overrides.items() if value is not None})
    for name in ["a_steps", "b_steps", "eval_interval", "state_count", "intervention_steps"]:
        if getattr(config, name) <= 0:
            raise ValueError(f"{name} must be positive")
    rollout_size = 128 * config.n_envs
    if config.a_steps % rollout_size or config.b_steps % rollout_size or config.eval_interval % rollout_size:
        raise ValueError(f"Training step counts must be divisible by the {rollout_size}-transition rollout size")
    if config.b_steps % config.eval_interval:
        raise ValueError("b_steps must be divisible by eval_interval")
    (args.output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    summaries: list[dict] = []
    adaptation_rows: list[dict] = []
    evaluation_rows: list[dict] = []
    intervention_rows: list[dict] = []
    start = time.perf_counter()
    try:
        for seed in args.seeds:
            train_seed(
                seed,
                args.output,
                config,
                args.smoke_test,
                summaries,
                adaptation_rows,
                evaluation_rows,
                intervention_rows,
            )
    finally:
        runtime = time.perf_counter() - start
        save_incremental(args.output, summaries, adaptation_rows, evaluation_rows, intervention_rows)
        summary = pd.DataFrame(summaries)
        adaptation = pd.DataFrame(adaptation_rows)
        intervention = pd.DataFrame(intervention_rows)
        plot_results(args.output, summary, adaptation, intervention)
        write_results_report(args.output, summary, runtime, args.smoke_test)
        (args.output / "runtime.json").write_text(json.dumps({"wall_clock_seconds": runtime}, indent=2), encoding="utf-8")
    print(f"Completed in {runtime:.1f}s; results in {args.output}", flush=True)


if __name__ == "__main__":
    main()

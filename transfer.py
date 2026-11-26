"""Transfer diagnostic (action shifts only). Train vanilla PPO through several phases, then branch at task
switches: how fast does each starting point learn the next task?

  continue   : keep training the old network (vanilla PPO)
  head_reset : fresh action head on the old hidden layers
  scratch    : a fresh network
  soften_T   : distill the old policy softened by temperature T, once, right at the switch
  head_scale_2 : divide the action head by 2 (exactly the softened policy, no distillation)

At the branch point we also record how much probability the network gives to the "correct" action,
i.e. the old greedy action relabeled under the new permutation (the old skill is optimal for the new task).

python transfer.py base   --envs CartPole-v1 --seeds 0      # vanilla run that saves switch checkpoints
python transfer.py branch --envs CartPole-v1 --seeds 0      # all branches (needs the base checkpoints)
python transfer.py --list base|branch                       # one line of arguments per job, for SLURM
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from plasticity.envs import ENVS, make_env, perm_size, permutations
from plasticity.methods import head_scale, policy_stats, soften
from run import N_ENVS, Continual, make_model

SWITCHES = [1, 3, 5]  # branch at the start of these phases (after 1, 3 and 5 phases of training)
CONDITIONS = ["continue", "head_reset", "scratch", "soften_1.5", "soften_2", "soften_4", "soften_8", "head_scale_2"]
SEEDS = list(range(5))


def out_dir(env_id, seed):
    return f"results/transfer/{env_id.replace('/', '-')}/{seed}"


def base(env_id, seed):
    torch.set_num_threads(1)
    phase_steps, n_phases = ENVS[env_id]
    perms = permutations(perm_size(env_id), n_phases, seed)
    perm = perms[0].copy()
    model = make_model(make_vec_env(lambda: make_env(env_id, perm), n_envs=N_ENVS, seed=seed), seed)
    cb = Continual("vanilla", perm, perms, phase_steps, reset_every=phase_steps)
    os.makedirs(out_dir(env_id, seed), exist_ok=True)
    for k in range(1, max(SWITCHES) + 1):
        model.learn(phase_steps, callback=cb, reset_num_timesteps=False)
        if k in SWITCHES:
            model.save(f"{out_dir(env_id, seed)}/switch{k}.zip")
            np.save(f"{out_dir(env_id, seed)}/switch{k}_obs.npy", cb.obs.numpy())  # last old-task states
    pd.DataFrame(cb.episodes, columns=["t", "return"]).to_csv(f"{out_dir(env_id, seed)}/base_returns.csv", index=False)


def branch(env_id, seed, k, cond):
    path = f"{out_dir(env_id, seed)}/switch{k}_{cond}.csv"
    if os.path.exists(path):
        return
    torch.set_num_threads(1)
    phase_steps, n_phases = ENVS[env_id]
    perms = permutations(perm_size(env_id), n_phases, seed)
    perm = perms[k].copy()
    env = make_vec_env(lambda: make_env(env_id, perm), n_envs=N_ENVS, seed=1000 + seed)
    if cond == "scratch":
        model = make_model(env, 1000 + seed)
    else:
        model = PPO.load(f"{out_dir(env_id, seed)}/switch{k}.zip", env=env, device="cpu")
    policy = model.policy
    obs = torch.as_tensor(np.load(f"{out_dir(env_id, seed)}/switch{k}_obs.npy"))
    if cond != "scratch":  # correct action = old greedy action, relabeled for the new permutation
        with torch.no_grad():
            greedy = policy.get_distribution(obs).distribution.probs.argmax(1).numpy()
        correct = np.argsort(perms[k])[perms[k - 1][greedy]]
    if cond == "head_reset":
        nn.init.orthogonal_(policy.action_net.weight, gain=0.01)  # SB3's action-head initialization
        nn.init.zeros_(policy.action_net.bias)
    elif cond.startswith("soften"):
        soften(policy, obs, float(cond.split("_")[1]))
    elif cond.startswith("head_scale"):
        head_scale(policy, obs, float(cond.split("_")[2]))
    if cond != "continue":
        policy.optimizer.state.clear()
    with torch.no_grad():
        probs = policy.get_distribution(obs).distribution.probs
    p_correct = probs[np.arange(len(obs)), correct].numpy() if cond != "scratch" else np.full(len(obs), np.nan)
    entropy, max_prob, logit_range = policy_stats(policy, obs)
    cb = Continual("vanilla", perm, [perms[k]], phase_steps, reset_every=phase_steps)
    model.learn(phase_steps, callback=cb, reset_num_timesteps=True)
    df = pd.DataFrame(cb.episodes, columns=["t", "return"])
    df["neg_log_p_correct"], df["entropy"], df["max_prob"], df["logit_range"] = \
        -np.log(p_correct + 1e-12).mean(), entropy, max_prob, logit_range
    df.to_csv(path, index=False)
    print("done", path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base", "branch"])
    p.add_argument("--envs", nargs="+", default=list(ENVS))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--switches", nargs="+", type=int, default=SWITCHES)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.stage == "base":
        jobs = [(e, s) for e in a.envs for s in a.seeds]
    else:
        jobs = [(e, s, k, c) for e in a.envs for s in a.seeds for k in a.switches for c in a.conditions]
    for job in jobs:
        if a.list:
            args = f"--envs {job[0]} --seeds {job[1]}"
            print(f"{a.stage} {args}" + (f" --switches {job[2]} --conditions {job[3]}" if a.stage == "branch" else ""))
        else:
            (base if a.stage == "base" else branch)(*job)

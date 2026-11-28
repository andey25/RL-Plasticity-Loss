"""Continual PPO: the task changes every phase. Runs one (shift, env, method, seed), or a sweep in parallel.

python run.py                                    # full sweep (action shifts), skips finished runs
python run.py --shift obs --methods vanilla soften
python run.py --list > jobs.txt                  # one line of arguments per run, for SLURM arrays
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

from plasticity.envs import ENVS, make_env, perm_size, permutations
from plasticity.methods import INTERVENTIONS, KEEP_ADAM, METHODS, OFFSET, PER_PHASE, PPO_KWARGS, SETUP, dormant_fraction, policy_stats

N_ENVS, N_STEPS = 8, 256
N_EVAL = 10  # greedy evaluation episodes at the end of each task


def make_model(env, seed, method="vanilla"):
    kwargs = dict(n_steps=N_STEPS, batch_size=256, ent_coef=0.01, seed=seed, device="cpu",
                  policy_kwargs=dict(activation_fn=torch.nn.ReLU, net_arch=[64, 64]))
    return PPO("MlpPolicy", env, **{**kwargs, **PPO_KWARGS.get(method, {})})


class Continual(BaseCallback):
    """Switches the task each phase, applies the intervention periodically, logs returns and network stats.
    At the end of each task (before the switch and any intervention) it evaluates the greedy policy on that task."""

    def __init__(self, method, perm, perms, phase_steps, reset_every, eval_env):
        super().__init__()
        self.method, self.perm, self.perms = method, perm, perms
        self.phase_steps, self.reset_every = phase_steps, reset_every
        self.next_reset = reset_every // 2 if method in OFFSET else reset_every
        self.obs, self.episodes, self.stats, self.evals = None, [], [], []
        self.eval_env, self.next_eval = eval_env, phase_steps

    def evaluate(self):
        """Mean return of N_EVAL greedy episodes on the current task (eval envs share the task permutation)."""
        r, _ = evaluate_policy(self.model, self.eval_env, n_eval_episodes=N_EVAL, deterministic=True, warn=False)
        self.evals.append((self.num_timesteps, self.num_timesteps // self.phase_steps - 1, r))

    def _on_rollout_start(self):
        t = self.num_timesteps
        if t >= self.next_eval:  # end of a task, evaluated before the task changes
            self.next_eval += self.phase_steps
            self.evaluate()
        self.perm[:] = self.perms[min(t // self.phase_steps, len(self.perms) - 1)]
        if t >= self.next_reset:
            self.next_reset += self.reset_every
            if self.method in INTERVENTIONS:
                INTERVENTIONS[self.method](self.model.policy, self.obs)
                if self.method not in KEEP_ADAM:
                    self.model.policy.optimizer.state.clear()

    def _on_rollout_end(self):
        obs = self.model.rollout_buffer.observations
        self.obs = torch.as_tensor(obs.reshape(-1, obs.shape[-1]), dtype=torch.float32)
        policy = self.model.policy
        weight_norm = sum(p.norm() ** 2 for p in policy.parameters()).sqrt().item()
        self.stats.append((self.num_timesteps, dormant_fraction(policy, self.obs), weight_norm,
                           *policy_stats(policy, self.obs)))

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append((self.num_timesteps, info["episode"]["r"]))
        return True


def run(shift, env_id, method, seed):
    path = f"results/{shift}/raw/{env_id.replace('/', '-')}/{method}_{seed}"
    if os.path.exists(f"{path}_eval.csv"):
        return
    torch.set_num_threads(1)
    phase_steps, n_phases = ENVS[env_id]
    perms = permutations(perm_size(env_id, shift), n_phases, seed, shift)
    perm = perms[0].copy()  # shared by all env copies, updated in place
    env = make_vec_env(lambda: make_env(env_id, perm, shift), n_envs=N_ENVS, seed=seed)
    eval_env = make_vec_env(lambda: make_env(env_id, perm, shift), n_envs=N_EVAL, seed=seed + 1000)
    model = make_model(env, seed, method)
    if method in SETUP:
        SETUP[method](model.policy)
    cb = Continual(method, perm, perms, phase_steps, phase_steps // PER_PHASE.get(method, 2), eval_env)
    model.learn(phase_steps * n_phases, callback=cb)
    cb.evaluate()  # end of the last task
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["t", "dormant", "weight_norm", "entropy", "max_prob", "logit_range"]
    pd.DataFrame(cb.stats, columns=cols).to_csv(f"{path}_stats.csv", index=False)
    pd.DataFrame(cb.episodes, columns=["t", "return"]).to_csv(f"{path}_returns.csv", index=False)
    pd.DataFrame(cb.evals, columns=["t", "task", "eval_return"]).to_csv(f"{path}_eval.csv", index=False)
    print("done", path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shift", nargs="+", default=["actions"])
    p.add_argument("--envs", nargs="+", default=list(ENVS))
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--list", action="store_true", help="print one line of arguments per run and exit")
    a = p.parse_args()
    jobs = [(sh, e, m, s) for sh in a.shift for e in a.envs for s in a.seeds for m in a.methods]
    jobs.sort(key=lambda j: -np.prod(ENVS[j[1]]))  # longest runs first
    if a.list:
        for sh, e, m, s in jobs:
            print(f"--shift {sh} --envs {e} --methods {m} --seeds {s}")
    elif len(jobs) == 1 or a.workers == 1:
        for job in jobs:
            run(*job)
    else:
        with Pool(a.workers, maxtasksperchild=1) as pool:
            pool.starmap(run, jobs, chunksize=1)

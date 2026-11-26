import gymnasium as gym
import minatar.gym
import numpy as np

minatar.gym.register_envs()

# env id -> (steps per phase, number of phases). The task changes every phase.
ENVS = {
    "CartPole-v1": (100_000, 10),
    "Acrobot-v1": (100_000, 10),
    "LunarLander-v3": (300_000, 6),
    "MinAtar/SpaceInvaders-v1": (300_000, 6),
}
# How the task changes: permute the action mapping, or permute the observation vector.
SHIFTS = ["actions", "obs"]


class PermuteActions(gym.ActionWrapper):
    """Applies a shared, mutable action permutation (updated in place at each task switch)."""

    def __init__(self, env, perm):
        super().__init__(env)
        self.perm = perm

    def action(self, action):
        return self.perm[action]


class PermuteObs(gym.ObservationWrapper):
    """Applies a shared, mutable permutation to the observation vector."""

    def __init__(self, env, perm):
        super().__init__(env)
        self.perm = perm

    def observation(self, obs):
        return obs[self.perm]


def base_env(env_id):
    env = gym.make(env_id)
    if env_id.startswith("MinAtar"):
        env = gym.wrappers.FlattenObservation(env)
    return env


def make_env(env_id, perm, shift="actions"):
    return (PermuteActions if shift == "actions" else PermuteObs)(base_env(env_id), perm)


def perm_size(env_id, shift="actions"):
    env = base_env(env_id)
    return env.action_space.n if shift == "actions" else env.observation_space.shape[0]


def permutations(n, n_phases, seed):
    """Phase 0 is the identity; each later phase is a new random permutation."""
    rng = np.random.default_rng(seed)
    perms = [np.arange(n)]
    while len(perms) < n_phases:
        p = rng.permutation(n)
        if not np.array_equal(p, perms[-1]):
            perms.append(p)
    return perms

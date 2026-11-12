from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv


class ReverseActionWrapper(gym.ActionWrapper):
    """Swap the two CartPole actions without changing observations."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.n != 2:
            raise ValueError("ReverseActionWrapper requires a two-action Discrete space")

    def action(self, action: int) -> int:
        action_int = int(action)
        if action_int not in (0, 1):
            raise ValueError(f"Expected action 0 or 1, got {action_int}")
        return 1 - action_int


def make_env(task: str, seed: int | None = None) -> gym.Env:
    if task not in {"A", "B"}:
        raise ValueError(f"Unknown task {task!r}; expected 'A' or 'B'")
    env: gym.Env = gym.make("CartPole-v1")
    if task == "B":
        env = ReverseActionWrapper(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def make_vec_env(task: str, base_seed: int, n_envs: int = 4) -> DummyVecEnv:
    factories: list[Callable[[], gym.Env]] = []
    for rank in range(n_envs):
        env_seed = base_seed + rank

        def factory(env_seed: int = env_seed) -> gym.Env:
            return make_env(task, env_seed)

        factories.append(factory)
    return DummyVecEnv(factories)

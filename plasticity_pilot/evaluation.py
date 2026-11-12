from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .envs import make_env


def evaluate_model(model, task: str, episode_seeds: Iterable[int]) -> list[float]:
    """Evaluate deterministic actions on independently seeded episodes."""
    returns: list[float] = []
    env = make_env(task)
    try:
        for seed in episode_seeds:
            obs, _ = env.reset(seed=int(seed))
            terminated = truncated = False
            episode_return = 0.0
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                episode_return += float(reward)
            returns.append(episode_return)
    finally:
        env.close()
    return returns


def collect_states(
    model,
    task: str,
    n_states: int,
    episode_seeds: Iterable[int],
) -> np.ndarray:
    """Collect raw float32 observations before deterministic policy actions."""
    seeds = list(episode_seeds)
    if not seeds:
        raise ValueError("At least one collection seed is required")
    states: list[np.ndarray] = []
    env = make_env(task)
    episode_index = 0
    try:
        while len(states) < n_states:
            seed = int(seeds[episode_index % len(seeds)] + episode_index // len(seeds))
            episode_index += 1
            obs, _ = env.reset(seed=seed)
            terminated = truncated = False
            while not (terminated or truncated) and len(states) < n_states:
                states.append(np.asarray(obs, dtype=np.float32).copy())
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(int(action))
    finally:
        env.close()
    result = np.stack(states).astype(np.float32, copy=False)
    assert result.shape == (n_states, 4)
    return result

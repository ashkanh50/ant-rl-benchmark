"""One evaluation protocol, used identically by all algorithms.

The metric is the mean undiscounted return of the *deterministic* policy over
N episodes, applied the same way to every algorithm and over a fixed,
reproducible set of episode seeds so that evaluation noise does not confound
the comparison.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# A policy is any callable: observation (np.ndarray, shape (obs_dim,)) -> action
PolicyFn = Callable[[np.ndarray], np.ndarray]


def evaluate_policy(
    policy_fn: PolicyFn,
    env_id: str,
    n_episodes: int = 10,
    eval_seed_base: int = 100_000,
    max_steps: int | None = None,
) -> dict:
    """Roll out a deterministic policy and summarise the return.

    Episode ``i`` is reset with seed ``eval_seed_base + i`` so that the same
    set of starting states is used for every evaluation and every algorithm.
    """
    import gymnasium as gym

    env = gym.make(env_id)
    returns, lengths = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=eval_seed_base + i)
        ep_ret, ep_len, done = 0.0, 0, False
        while not done:
            action = np.asarray(policy_fn(obs), dtype=np.float32)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            ep_len += 1
            done = terminated or truncated
            if max_steps is not None and ep_len >= max_steps:
                break
        returns.append(ep_ret)
        lengths.append(ep_len)
    env.close()
    returns = np.asarray(returns, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    return {
        "mean": float(returns.mean()),
        "std": float(returns.std()),
        "len_mean": float(lengths.mean()),
        "returns": returns.tolist(),
    }


def sb3_policy_fn(model, vecnorm=None) -> PolicyFn:
    """Wrap a Stable-Baselines3 model as a deterministic PolicyFn.

    If ``vecnorm`` (a ``VecNormalize``) is given, observations are normalised
    with its frozen running statistics before prediction, so the policy sees the
    same input distribution at evaluation time as during training. The return is
    always measured on the raw, unnormalised environment inside ``evaluate_policy``.
    """

    def _fn(obs: np.ndarray) -> np.ndarray:
        if vecnorm is not None:
            obs = vecnorm.normalize_obs(obs)
        action, _ = model.predict(obs, deterministic=True)
        return action

    return _fn

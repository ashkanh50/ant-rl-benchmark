"""Shared utilities: seeding, environment construction, config loading, logging.

These helpers are used by *every* algorithm so that the comparison is fair:
the same seeding discipline, the same environment, and the same on-disk layout
are applied regardless of which algorithm is being trained.
"""
from __future__ import annotations

import csv
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_global_seeds(seed: int) -> None:
    """Seed every source of randomness we can reach.

    Note: full bit-for-bit determinism is not guaranteed on GPU, but this makes
    runs statistically reproducible and removes uncontrolled seed variation,
    which is the property we need for a fair multi-seed comparison.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer_cuda: bool = True) -> str:
    try:
        import torch

        if prefer_cuda and torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def make_env(env_id: str, seed: int | None = None, monitor: bool = False):
    """Create a single Gymnasium environment with optional Monitor wrapper.

    The action space is seeded as well so that any sampling from it (used by
    some exploration schemes) is reproducible.
    """
    import gymnasium as gym

    env = gym.make(env_id)
    if monitor:
        from stable_baselines3.common.monitor import Monitor

        env = Monitor(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str, overrides: dict[str, Any] | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


# --------------------------------------------------------------------------- #
# Run layout
# --------------------------------------------------------------------------- #
@dataclass
class RunPaths:
    """Canonical on-disk layout for one (algorithm, seed) run.

    <root>/<algo>/seed_<seed>/
        checkpoints/      model + optimizer state for auto-resume
        eval_log.csv      unified evaluation metric over time (primary signal)
        tb/               TensorBoard logs
        config_used.yaml  exact resolved config for this run
    """

    root: str
    algo: str
    seed: int

    @property
    def run_dir(self) -> str:
        return os.path.join(self.root, self.algo, f"seed_{self.seed}")

    @property
    def ckpt_dir(self) -> str:
        return os.path.join(self.run_dir, "checkpoints")

    @property
    def tb_dir(self) -> str:
        return os.path.join(self.run_dir, "tb")

    @property
    def eval_csv(self) -> str:
        return os.path.join(self.run_dir, "eval_log.csv")

    @property
    def last_ckpt(self) -> str:
        return os.path.join(self.ckpt_dir, "last_checkpoint")

    def make_dirs(self) -> "RunPaths":
        for d in (self.run_dir, self.ckpt_dir, self.tb_dir):
            os.makedirs(d, exist_ok=True)
        return self


# --------------------------------------------------------------------------- #
# Unified evaluation CSV logger
# --------------------------------------------------------------------------- #
EVAL_FIELDS = [
    "algo",
    "seed",
    "step",
    "eval_return_mean",
    "eval_return_std",
    "eval_len_mean",
    "wall_time_s",
]


class EvalCSVLogger:
    """Append-only CSV of the evaluation metric.

    Every algorithm writes the same schema, so aggregation across algorithms
    and seeds is a single read. Appending (rather than rewriting) means a
    Colab disconnect never loses already-written rows.
    """

    def __init__(self, path: str, algo: str, seed: int):
        self.path = path
        self.algo = algo
        self.seed = seed
        self._t0 = time.time()
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=EVAL_FIELDS).writeheader()

    def log(self, step: int, ret_mean: float, ret_std: float, len_mean: float) -> None:
        row = {
            "algo": self.algo,
            "seed": self.seed,
            "step": int(step),
            "eval_return_mean": float(ret_mean),
            "eval_return_std": float(ret_std),
            "eval_len_mean": float(len_mean),
            "wall_time_s": round(time.time() - self._t0, 2),
        }
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=EVAL_FIELDS).writerow(row)

    def last_logged_step(self) -> int:
        """Largest step already in the CSV (used to skip re-eval after resume)."""
        if not os.path.exists(self.path):
            return -1
        last = -1
        with open(self.path, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    last = max(last, int(r["step"]))
                except (KeyError, ValueError):
                    continue
        return last

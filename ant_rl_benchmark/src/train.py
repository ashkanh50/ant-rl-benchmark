"""Unified training entry point for the Ant-v4 locomotion benchmark.

    python -m src.train --config configs/ddpg.yaml --seed 0 --steps 1000000

DDPG and A2C use Stable-Baselines3; D4PG uses the project's own implementation
(src/algos/d4pg.py). All three share the same evaluation protocol, the same CSV
log schema, the same seeding, and auto-resume across interruptions (e.g. Colab
disconnects), so results are directly comparable and reproducible.
"""
from __future__ import annotations

import argparse
import os

import yaml

from src.common.evaluation import evaluate_policy, sb3_policy_fn
from src.common.utils import (
    EvalCSVLogger,
    RunPaths,
    get_device,
    load_config,
    make_env,
    set_global_seeds,
)


# --------------------------------------------------------------------------- #
# Stable-Baselines3 path (DDPG, A2C)
# --------------------------------------------------------------------------- #
def _build_sb3_model(cfg, env, seed, paths, device):
    import numpy as np
    from stable_baselines3 import A2C, DDPG
    from stable_baselines3.common.noise import (
        NormalActionNoise,
        OrnsteinUhlenbeckActionNoise,
    )

    common = dict(
        policy="MlpPolicy",
        env=env,
        gamma=cfg["gamma"],
        learning_rate=cfg["learning_rate"],
        seed=seed,
        device=device,
        tensorboard_log=paths.tb_dir,
        verbose=0,
        policy_kwargs=dict(net_arch=cfg["net_arch"]),
    )

    if cfg["algo"] == "ddpg":
        n_act = env.action_space.shape[0]
        sigma = cfg["exploration_sigma"] * np.ones(n_act)
        if cfg.get("exploration_type", "ou") == "ou":
            noise = OrnsteinUhlenbeckActionNoise(
                mean=np.zeros(n_act), sigma=sigma, theta=cfg.get("ou_theta", 0.15)
            )
        else:
            noise = NormalActionNoise(mean=np.zeros(n_act), sigma=sigma)
        return DDPG(
            **common,
            buffer_size=cfg["buffer_size"],
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            tau=cfg["tau"],
            train_freq=cfg.get("train_freq", 1),
            gradient_steps=cfg.get("gradient_steps", 1),
            action_noise=noise,
        )

    if cfg["algo"] in ("a2c", "vanilla_ac"):
        return A2C(
            **common,
            n_steps=cfg["n_steps"],
            gae_lambda=cfg.get("gae_lambda", 1.0),
            ent_coef=cfg.get("ent_coef", 0.0),
            vf_coef=cfg.get("vf_coef", 0.5),
            max_grad_norm=cfg.get("max_grad_norm", 0.5),
            use_rms_prop=cfg.get("use_rms_prop", True),
        )
    raise ValueError(f"Unsupported SB3 algo: {cfg['algo']}")


def _train_sb3(cfg, seed, total_steps, paths, device, eval_episodes, eval_freq,
               checkpoint_freq):
    from stable_baselines3 import A2C, DDPG
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    set_global_seeds(seed)
    algo = cfg["algo"]
    algo_cls = {"ddpg": DDPG, "a2c": A2C, "vanilla_ac": A2C}[algo]
    on_policy = algo in ("a2c", "vanilla_ac")
    normalize = on_policy and bool(cfg.get("normalize", False))

    model_path = os.path.join(paths.ckpt_dir, "model.zip")
    rb_path = os.path.join(paths.ckpt_dir, "replay_buffer.pkl")
    vecnorm_path = os.path.join(paths.ckpt_dir, "vecnormalize.pkl")
    resume = os.path.exists(model_path)

    def make_base():
        return make_env(cfg["env_id"], seed=seed, monitor=True)

    # On-policy methods normalise observations and rewards (VecNormalize); the
    # off-policy methods learn from the raw environment. The normalisation
    # statistics are checkpointed with the model so a resumed run stays consistent.
    if normalize:
        if resume and os.path.exists(vecnorm_path):
            venv = VecNormalize.load(vecnorm_path, DummyVecEnv([make_base]))
            venv.training = True
            venv.norm_reward = True
        else:
            venv = VecNormalize(DummyVecEnv([make_base]), norm_obs=True,
                                norm_reward=True, clip_obs=10.0, gamma=cfg["gamma"])
        env, vecnorm = venv, venv
    else:
        env, vecnorm = make_base(), None

    if resume:
        model = algo_cls.load(model_path, env=env, device=device,
                              tensorboard_log=paths.tb_dir)
        if hasattr(model, "load_replay_buffer") and os.path.exists(rb_path):
            model.load_replay_buffer(rb_path)
        reset_timesteps = False
        print(f"[{algo}] resumed at {model.num_timesteps} timesteps")
    else:
        model = _build_sb3_model(cfg, env, seed, paths, device)
        reset_timesteps = True

    logger = EvalCSVLogger(paths.eval_csv, cfg.get("name", algo), seed)
    best = {"r": None}

    def _save_ckpt():
        model.save(model_path)
        if hasattr(model, "save_replay_buffer"):
            model.save_replay_buffer(rb_path)
        if vecnorm is not None:
            vecnorm.save(vecnorm_path)

    class _Callback(BaseCallback):
        def __init__(self):
            super().__init__()
            self._last_eval = model.num_timesteps
            self._last_ckpt = model.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps - self._last_eval >= eval_freq:
                self._last_eval = self.num_timesteps
                res = evaluate_policy(sb3_policy_fn(self.model, vecnorm),
                                      cfg["env_id"], eval_episodes)
                logger.log(self.num_timesteps, res["mean"], res["std"],
                           res["len_mean"])
                if best["r"] is None or res["mean"] > best["r"]:
                    best["r"] = res["mean"]
                    self.model.save(os.path.join(
                        paths.ckpt_dir,
                        f"best_{res['mean']:+.1f}_{self.num_timesteps}.zip"))
                    if vecnorm is not None:
                        vecnorm.save(os.path.join(paths.ckpt_dir,
                                                  "best_vecnormalize.pkl"))
                print(f"[{algo} seed={seed}] step {self.num_timesteps}: "
                      f"eval {res['mean']:.1f} (best {best['r']:.1f})")
            if self.num_timesteps - self._last_ckpt >= checkpoint_freq:
                self._last_ckpt = self.num_timesteps
                _save_ckpt()
            return True

    remaining = total_steps - model.num_timesteps
    if remaining <= 0:
        print(f"[{algo}] already at {model.num_timesteps} >= {total_steps}")
        return
    model.learn(total_timesteps=remaining, callback=_Callback(),
                reset_num_timesteps=reset_timesteps, tb_log_name="sb3")
    _save_ckpt()
    env.close()
    print(f"[{algo} seed={seed}] done at {model.num_timesteps}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Train one algorithm/seed.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="override total_steps")
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    ap.add_argument("--eval-freq", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--checkpoint-freq", type=int, default=None)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config key, e.g. --override learning_starts=200 "
                         "(repeatable; useful for smoke tests and ablations)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.override:
        if "=" not in item:
            raise SystemExit(f"--override expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        cfg[key] = yaml.safe_load(raw)
    total_steps = args.steps or cfg["total_steps"]
    eval_freq = args.eval_freq or cfg.get("eval_freq", 10_000)
    eval_episodes = args.eval_episodes or cfg.get("eval_episodes", 10)
    checkpoint_freq = args.checkpoint_freq or cfg.get("checkpoint_freq", 25_000)
    device = args.device or get_device()

    paths = RunPaths(args.logdir, cfg.get("name", cfg["algo"]), args.seed).make_dirs()
    with open(os.path.join(paths.run_dir, "config_used.yaml"), "w",
              encoding="utf-8") as fh:
        yaml.safe_dump({**cfg, "total_steps": total_steps, "seed": args.seed,
                        "device": device}, fh)

    print(f"=== Training {cfg.get('name', cfg['algo'])} | seed={args.seed} "
          f"| steps={total_steps} | device={device} ===")

    if cfg["algo"] in ("ddpg", "a2c", "vanilla_ac"):
        _train_sb3(cfg, args.seed, total_steps, paths, device, eval_episodes,
                   eval_freq, checkpoint_freq)
    elif cfg["algo"] == "d4pg":
        from src.algos.d4pg import train_d4pg
        train_d4pg(cfg, args.seed, total_steps, paths, device, eval_episodes,
                   eval_freq, checkpoint_freq)
    else:
        raise ValueError(f"Unknown algo: {cfg['algo']}")


if __name__ == "__main__":
    main()

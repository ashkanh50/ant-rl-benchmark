"""Gait analysis: roll out a trained policy and measure *real* locomotion metrics
to replace any hand-quoted gait numbers.

For a given checkpoint it reports, averaged over evaluation episodes:
  - forward speed (m/s) and distance travelled (m)
  - mean / peak actuator torque (N.m) and normalised action magnitude
  - mechanical cost of transport (dimensionless): energy / (m g d)
  - torso vertical oscillation (cm)
  - per-foot duty factor (fraction of time in ground contact)
and writes a gait (footfall) diagram for one representative episode.

Foot contacts are detected directly from the MuJoCo contact list (any geom
touching a worldbody/floor geom), so no environment-specific geom names are
assumed. Duty factor / gait pattern are reported with that caveat.

Usage:
  python -m src.gait_analysis --algo d4pg --config configs/d4pg.yaml \\
      --checkpoint runs/d4pg/seed_0/checkpoints/best_XXXX.pt --out runs/d4pg/seed_0/gait
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np


# --------------------------------------------------------------------------- #
# Policy loading (SB3 for DDPG/A2C, custom actor for D4PG)
# --------------------------------------------------------------------------- #
def _load_vecnorm(checkpoint):
    """Load saved VecNormalize stats sitting next to a checkpoint, if any."""
    import pickle

    d = os.path.dirname(checkpoint)
    for name in ("best_vecnormalize.pkl", "vecnormalize.pkl"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                return pickle.load(fh)
    return None


def make_policy(algo, cfg, checkpoint, env, device):
    if algo in ("ddpg", "a2c", "vanilla_ac"):
        from stable_baselines3 import A2C, DDPG

        model = {"ddpg": DDPG, "a2c": A2C, "vanilla_ac": A2C}[algo].load(
            checkpoint, device=device)
        vecnorm = _load_vecnorm(checkpoint)

        def predict(obs):
            if vecnorm is not None:
                obs = vecnorm.normalize_obs(obs)
            return model.predict(obs, deterministic=True)[0]

        return predict

    if algo == "d4pg":
        import torch

        from src.algos.d4pg import DeterministicActor

        obs_n = env.observation_space.shape[0]
        act_n = env.action_space.shape[0]
        actor = DeterministicActor(obs_n, act_n,
                                   tuple(cfg.get("net_arch", [400, 300]))).to(device)
        state = torch.load(checkpoint, map_location=device)
        if isinstance(state, dict) and "actor" in state:
            state = state["actor"]
        actor.load_state_dict(state)
        actor.eval()

        def predict(obs):
            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                return actor(o).squeeze(0).cpu().numpy()

        return predict

    raise ValueError(f"Unknown algo: {algo}")


# --------------------------------------------------------------------------- #
# Rollout with physics introspection
# --------------------------------------------------------------------------- #
def _floor_geoms(model):
    """Geoms attached to the worldbody (body 0): the ground plane(s)."""
    return {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0}


def _foot_contacts(data, floor_set):
    """Return the set of non-floor geom ids currently touching a floor geom."""
    feet = set()
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in floor_set and g2 not in floor_set:
            feet.add(g2)
        elif g2 in floor_set and g1 not in floor_set:
            feet.add(g1)
    return feet


def rollout(policy, env, seed):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    model, data = u.model, u.data
    dt = float(u.dt)
    n_act = env.action_space.shape[0]
    gear = np.asarray(model.actuator_gear[:, 0]) if model.nu else np.full(n_act, 150.0)
    floor_set = _floor_geoms(model)

    rec = {"x": [], "z": [], "vx": [], "act_norm": [], "torque_norm": [],
           "power": [], "contacts": []}
    ep_ret = 0.0
    done = False
    while not done:
        a = np.asarray(policy(obs), dtype=np.float32)
        obs, r, term, trunc, _ = env.step(a)
        ep_ret += float(r)
        done = term or trunc

        qpos, qvel = data.qpos, data.qvel
        jvel = qvel[6:6 + n_act]
        torque = a * gear[:n_act]
        rec["x"].append(float(qpos[0]))
        rec["z"].append(float(qpos[2]))
        rec["vx"].append(float(qvel[0]))
        rec["act_norm"].append(float(np.linalg.norm(a)))
        rec["torque_norm"].append(float(np.linalg.norm(torque)))
        rec["power"].append(float(np.sum(np.abs(torque * jvel))))
        try:
            rec["contacts"].append(_foot_contacts(data, floor_set))
        except Exception:  # noqa: BLE001 (contact API differences degrade gracefully)
            rec["contacts"].append(set())

    total_mass = float(model.body_mass.sum())
    return rec, ep_ret, dt, total_mass


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def episode_metrics(rec, ep_ret, dt, total_mass, g=9.81):
    x = np.asarray(rec["x"])
    z = np.asarray(rec["z"])
    distance = float(x[-1] - x[0])
    duration = len(x) * dt
    energy = float(np.sum(rec["power"]) * dt)
    cot = energy / (total_mass * g * abs(distance)) if abs(distance) > 1e-6 else float("nan")

    # feet = geom ids seen in contact at any point this episode
    feet = sorted({gid for s in rec["contacts"] for gid in s})
    duty = {}
    for gid in feet:
        duty[gid] = float(np.mean([1.0 if gid in s else 0.0 for s in rec["contacts"]]))

    return {
        "return": ep_ret,
        "length": len(x),
        "forward_speed_mps": float(np.mean(rec["vx"])),
        "net_distance_m": distance,
        "duration_s": duration,
        "mean_torque_Nm": float(np.mean(rec["torque_norm"])),
        "peak_torque_Nm": float(np.max(rec["torque_norm"])),
        "mean_action_norm": float(np.mean(rec["act_norm"])),
        "cost_of_transport": cot,
        "torso_vertical_osc_cm": float(np.std(z) * 100.0),
        "n_feet_detected": len(feet),
        "duty_factor_mean": float(np.mean(list(duty.values()))) if duty else float("nan"),
        "_feet_ids": feet,
        "_duty_per_foot": duty,
    }


def gait_diagram(rec, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feet = sorted({gid for s in rec["contacts"] for gid in s})
    if not feet:
        return
    mat = np.array([[1.0 if gid in s else 0.0 for s in rec["contacts"]] for gid in feet])
    plt.figure(figsize=(8, 0.6 * len(feet) + 1.2))
    plt.imshow(mat, aspect="auto", cmap="Greys", interpolation="nearest")
    plt.yticks(range(len(feet)), [f"foot {i + 1}" for i in range(len(feet))])
    plt.xlabel("Environment step")
    plt.title("Gait diagram (black = ground contact)")
    plt.tight_layout()
    plt.savefig(out_path + ".pdf")
    plt.savefig(out_path + ".png", dpi=150)
    plt.close()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Gait analysis of a trained policy.")
    ap.add_argument("--algo", required=True, choices=["ddpg", "a2c", "d4pg"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--env", default=None, help="override env_id from config")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from src.common.utils import get_device, load_config, make_env

    cfg = load_config(args.config)
    env_id = args.env or cfg["env_id"]
    device = args.device or get_device()
    os.makedirs(os.path.join(args.out, "figs"), exist_ok=True)

    env = make_env(env_id)
    policy = make_policy(args.algo, cfg, args.checkpoint, env, device)

    per_ep, first_rec = [], None
    for i in range(args.episodes):
        rec, ep_ret, dt, mass = rollout(policy, env, seed=args.seed + i)
        per_ep.append(episode_metrics(rec, ep_ret, dt, mass))
        if first_rec is None:
            first_rec = rec
    env.close()

    # aggregate (mean over episodes), excluding private fields
    keys = [k for k in per_ep[0] if not k.startswith("_")]
    agg = {k: float(np.nanmean([m[k] for m in per_ep])) for k in keys}
    agg["algo"] = args.algo
    agg["episodes"] = args.episodes

    with open(os.path.join(args.out, "gait_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"aggregate": agg, "per_episode": per_ep}, fh, indent=2)
    with open(os.path.join(args.out, "gait_metrics.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg.keys()))
        w.writeheader()
        w.writerow(agg)
    gait_diagram(first_rec, os.path.join(args.out, "figs", "gait_diagram"))

    print(f"=== Gait metrics ({args.algo}, {args.episodes} episodes) ===")
    for k in keys:
        print(f"  {k:24s} {agg[k]:.3f}")
    print(f"Wrote gait_metrics.json/.csv and figs/gait_diagram.* to {args.out}")
    if agg.get("n_feet_detected", 0) not in (4,):
        print(f"NOTE: detected {agg.get('n_feet_detected')} contacting geoms "
              f"(Ant has 4 feet); check the gait diagram before quoting duty factors.")


if __name__ == "__main__":
    main()

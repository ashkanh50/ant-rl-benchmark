"""Self-contained D4PG (Distributed Distributional DDPG) for continuous control.

A plain-PyTorch implementation with no dependency on any third-party RL
library. Network shapes and default hyper-parameters follow the reference
D4PG design; the value-distribution support [v_min, v_max] is a configurable
setting so its effect on Ant-v4 can be studied as an ablation (configs/d4pg.yaml
versus configs/d4pg_fixed.yaml).

References:
  Barth-Maron et al., "Distributed Distributional Deterministic Policy
  Gradients", ICLR 2018; Bellemare et al., "A Distributional Perspective on
  Reinforcement Learning", ICML 2017 (categorical projection).
"""
from __future__ import annotations

import os
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.evaluation import evaluate_policy
from src.common.utils import EvalCSVLogger, RunPaths, make_env, set_global_seeds

Transition = namedtuple("Transition", ["state", "action", "reward", "last_state"])


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class DeterministicActor(nn.Module):
    def __init__(self, obs_size: int, act_size: int, hidden=(400, 300)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(obs_size, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, act_size), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class DistributionalCritic(nn.Module):
    def __init__(self, obs_size, act_size, n_atoms, v_min, v_max, hidden=(400, 300)):
        super().__init__()
        h1, h2 = hidden
        self.obs_net = nn.Sequential(nn.Linear(obs_size, h1), nn.ReLU())
        self.out_net = nn.Sequential(
            nn.Linear(h1 + act_size, h2), nn.ReLU(),
            nn.Linear(h2, n_atoms),
        )
        delta = (v_max - v_min) / (n_atoms - 1)
        self.register_buffer("supports", torch.arange(v_min, v_max + 1e-6, delta))
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta = delta

    def forward(self, obs, act):
        o = self.obs_net(obs)
        return self.out_net(torch.cat([o, act], dim=1))  # logits over atoms

    def distr_to_q(self, logits):
        probs = F.softmax(logits, dim=1)
        return (probs * self.supports).sum(dim=1, keepdim=True)


def distr_projection(next_distr, rewards, dones, gamma, n_atoms, v_min, v_max):
    """Categorical projection of the n-step distributional Bellman target."""
    batch_size = len(rewards)
    proj = np.zeros((batch_size, n_atoms), dtype=np.float32)
    delta_z = (v_max - v_min) / (n_atoms - 1)
    for atom in range(n_atoms):
        tz = np.minimum(v_max, np.maximum(v_min, rewards + (v_min + atom * delta_z) * gamma))
        b = (tz - v_min) / delta_z
        l = np.floor(b).astype(np.int64)
        u = np.ceil(b).astype(np.int64)
        eq = u == l
        proj[eq, l[eq]] += next_distr[eq, atom]
        ne = u != l
        proj[ne, l[ne]] += next_distr[ne, atom] * (u - b)[ne]
        proj[ne, u[ne]] += next_distr[ne, atom] * (b - l)[ne]
    if dones.any():
        proj[dones] = 0.0
        tz = np.minimum(v_max, np.maximum(v_min, rewards[dones]))
        b = (tz - v_min) / delta_z
        l = np.floor(b).astype(np.int64)
        u = np.ceil(b).astype(np.int64)
        eq = u == l
        eq_d = dones.copy(); eq_d[dones] = eq
        if eq_d.any():
            proj[eq_d, l[eq]] = 1.0
        ne = u != l
        ne_d = dones.copy(); ne_d[dones] = ne
        if ne_d.any():
            proj[ne_d, l[ne]] = (u - b)[ne]
            proj[ne_d, u[ne]] = (b - l)[ne]
    return proj


# --------------------------------------------------------------------------- #
# Replay buffer + n-step collector
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf: deque = deque(maxlen=capacity)

    def __len__(self):
        return len(self.buf)

    def add(self, tr: Transition):
        self.buf.append(tr)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, len(self.buf), size=batch_size)
        return [self.buf[i] for i in idx]


class NStepCollector:
    """Single-env collector producing first-last n-step transitions.

    For each emitted transition: ``reward`` is the discounted sum over the
    window (sum_i gamma^i r_i) and ``last_state`` is the state n steps later, or
    ``None`` if the episode ended within the window (terminal -> no bootstrap).
    This matches ptan.ExperienceSourceFirstLast(steps_count=n).
    """

    def __init__(self, env, actor, device, gamma, n_steps, sigma):
        self.env = env
        self.actor = actor
        self.device = device
        self.gamma = gamma
        self.n = n_steps
        self.sigma = sigma
        self.window: list = []
        self.ep_ret = 0.0
        self.ep_len = 0
        self.state, _ = self.env.reset()

    @torch.no_grad()
    def _select_action(self, state):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        mu = self.actor(s).squeeze(0).cpu().numpy()
        a = mu + self.sigma * np.random.normal(size=mu.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def _make(self, last_state):
        s0, a0, _ = self.window[0]
        R = 0.0
        for i, (_, _, r) in enumerate(self.window):
            R += (self.gamma ** i) * r
        return Transition(s0, a0, R, last_state)

    def step(self):
        """Advance one env step; return (list_of_transitions, episode_info|None)."""
        action = self._select_action(self.state)
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated
        self.window.append((self.state, action, float(reward)))
        self.ep_ret += reward
        self.ep_len += 1
        self.state = next_state
        out = []
        if done:
            while self.window:
                out.append(self._make(None))  # terminal: no bootstrap
                self.window.pop(0)
            info = (self.ep_ret, self.ep_len)
            self.ep_ret, self.ep_len = 0.0, 0
            self.state, _ = self.env.reset()
            return out, info
        if len(self.window) == self.n:
            out.append(self._make(self.state))  # bootstrap from current state
            self.window.pop(0)
        return out, None


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _unpack(batch, device):
    states, actions, rewards, dones, last_states = [], [], [], [], []
    for tr in batch:
        states.append(tr.state)
        actions.append(tr.action)
        rewards.append(tr.reward)
        done = tr.last_state is None
        dones.append(done)
        last_states.append(tr.state if done else tr.last_state)
    states_v = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
    actions_v = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device)
    rewards_v = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device)
    last_v = torch.as_tensor(np.asarray(last_states), dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(np.asarray(dones), dtype=torch.bool, device=device)
    return states_v, actions_v, rewards_v, dones_t, last_v


def _soft_update(target: nn.Module, source: nn.Module, tau: float):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * sp.data)


def train_d4pg(cfg: dict, seed: int, total_steps: int, paths: RunPaths,
               device: str, eval_episodes: int, eval_freq: int,
               checkpoint_freq: int) -> None:
    set_global_seeds(seed)
    from torch.utils.tensorboard.writer import SummaryWriter

    env = make_env(cfg["env_id"], seed=seed)
    obs_size = env.observation_space.shape[0]
    act_size = env.action_space.shape[0]

    hidden = tuple(cfg.get("net_arch", [400, 300]))
    n_atoms = cfg["n_atoms"]
    v_min, v_max = cfg["v_min"], cfg["v_max"]
    gamma = cfg["gamma"]
    n_steps = cfg["n_steps"]
    tau = cfg["tau"]
    batch_size = cfg["batch_size"]
    lr = cfg["learning_rate"]
    replay_size = cfg["buffer_size"]
    replay_initial = cfg["learning_starts"]
    sigma = cfg["exploration_sigma"]

    actor = DeterministicActor(obs_size, act_size, hidden).to(device)
    critic = DistributionalCritic(obs_size, act_size, n_atoms, v_min, v_max, hidden).to(device)
    tgt_actor = DeterministicActor(obs_size, act_size, hidden).to(device)
    tgt_critic = DistributionalCritic(obs_size, act_size, n_atoms, v_min, v_max, hidden).to(device)
    tgt_actor.load_state_dict(actor.state_dict())
    tgt_critic.load_state_dict(critic.state_dict())

    act_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    crt_opt = torch.optim.Adam(critic.parameters(), lr=lr)

    start_step = 0
    best_reward = None
    ckpt_file = paths.last_ckpt + ".pt"
    if os.path.exists(ckpt_file):
        ck = torch.load(ckpt_file, map_location=device)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        tgt_actor.load_state_dict(ck["tgt_actor"])
        tgt_critic.load_state_dict(ck["tgt_critic"])
        act_opt.load_state_dict(ck["act_opt"])
        crt_opt.load_state_dict(ck["crt_opt"])
        start_step = ck["step"]
        best_reward = ck["best_reward"]
        print(f"[d4pg] resumed from step {start_step} (best={best_reward})")

    writer = SummaryWriter(log_dir=paths.tb_dir)
    logger = EvalCSVLogger(paths.eval_csv, cfg.get("name", "d4pg"), seed)
    collector = NStepCollector(env, actor, device, gamma, n_steps, sigma)
    buffer = ReplayBuffer(replay_size)

    def policy_fn(obs):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            return actor(o).squeeze(0).cpu().numpy()

    def save_ckpt(step):
        torch.save({
            "step": step, "best_reward": best_reward,
            "actor": actor.state_dict(), "critic": critic.state_dict(),
            "tgt_actor": tgt_actor.state_dict(), "tgt_critic": tgt_critic.state_dict(),
            "act_opt": act_opt.state_dict(), "crt_opt": crt_opt.state_dict(),
        }, ckpt_file)

    step = start_step
    while step < total_steps:
        step += 1
        transitions, ep_info = collector.step()
        for tr in transitions:
            buffer.add(tr)
        if ep_info is not None:
            writer.add_scalar("train/episode_return", ep_info[0], step)
            writer.add_scalar("train/episode_len", ep_info[1], step)

        if len(buffer) >= replay_initial:
            batch = buffer.sample(batch_size)
            states_v, actions_v, rewards_v, dones_t, last_v = _unpack(batch, device)

            # --- critic (categorical / distributional Bellman) ---
            crt_opt.zero_grad()
            logits_v = critic(states_v, actions_v)
            last_act_v = tgt_actor(last_v)
            last_distr_v = F.softmax(tgt_critic(last_v, last_act_v), dim=1)
            proj = distr_projection(
                last_distr_v.detach().cpu().numpy(),
                rewards_v.cpu().numpy(), dones_t.cpu().numpy(),
                gamma ** n_steps, n_atoms, v_min, v_max,
            )
            proj_v = torch.as_tensor(proj, device=device)
            critic_loss = (-F.log_softmax(logits_v, dim=1) * proj_v).sum(dim=1).mean()
            critic_loss.backward()
            crt_opt.step()

            # --- actor (maximise expected Q of current action) ---
            act_opt.zero_grad()
            cur_act_v = actor(states_v)
            actor_loss = -critic.distr_to_q(critic(states_v, cur_act_v)).mean()
            actor_loss.backward()
            act_opt.step()

            _soft_update(tgt_actor, actor, tau)
            _soft_update(tgt_critic, critic, tau)

            if step % 100 == 0:
                writer.add_scalar("loss/critic", critic_loss.item(), step)
                writer.add_scalar("loss/actor", actor_loss.item(), step)

        if step % eval_freq == 0:
            res = evaluate_policy(policy_fn, cfg["env_id"], eval_episodes)
            writer.add_scalar("eval/return_mean", res["mean"], step)
            logger.log(step, res["mean"], res["std"], res["len_mean"])
            if best_reward is None or res["mean"] > best_reward:
                best_reward = res["mean"]
                torch.save(actor.state_dict(),
                           os.path.join(paths.ckpt_dir, f"best_{res['mean']:+.1f}_{step}.pt"))
            print(f"[d4pg seed={seed}] step {step}: eval {res['mean']:.1f} "
                  f"(best {best_reward:.1f})")

        if step % checkpoint_freq == 0:
            save_ckpt(step)

    # For very short runs (e.g. smoke tests) the periodic eval may never have
    # fired; run one final evaluation so the metric log and best_reward exist.
    if best_reward is None:
        res = evaluate_policy(policy_fn, cfg["env_id"], eval_episodes)
        logger.log(step, res["mean"], res["std"], res["len_mean"])
        best_reward = res["mean"]
    save_ckpt(step)
    writer.close()
    env.close()
    print(f"[d4pg seed={seed}] done at step {step}, best eval {best_reward:.1f}")

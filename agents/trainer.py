"""CTDE training loop — IMPLEMENTATION.md section 2.2.

Phase 2 implements the **Independent (competitive)** mode: each agency has its
own DQNAgent and learns on its own reward r_i (lambda=0), while the shared pool
is allocated greedily by the environment (severity priority). The VDN
cooperative mode is added in Phase 3 via `_learn_vdn` — the episode loop,
domain randomization, epsilon schedule and persistence are shared.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from env import AGENCIES, DisasterEnv

import itertools

import torch.nn as nn
import torch.nn.functional as F

from .dqn import DQNAgent, JointReplayBuffer
from .qmix import QMixer


@dataclass
class TrainConfig:
    mode: str = "independent"           # "independent" | "vdn" | "qmix"
    lambda_coop: float = 0.0            # cooperation incentive for the reward
    # Phase 6 stretch: feed lambda into the observation and randomize it per
    # episode so ONE policy spans the whole competitive<->cooperative slider.
    lambda_conditioned: bool = False
    mix_embed: int = 32                 # QMIX mixing embedding dim
    episodes: int = 3000
    # domain randomization ranges (IMPLEMENTATION.md 1.6) — non-negotiable
    sev_range: tuple[float, float] = (0.2, 1.0)
    pool_range: tuple[int, int] = (4, 12)
    # env shape
    grid: int = 10
    n_candidates: int = 5
    horizon: int = 60
    # DQN hyperparameters (IMPLEMENTATION.md 2.3)
    hidden: tuple[int, int] = (128, 128)
    gamma: float = 0.99
    lr: float = 1e-3
    batch: int = 64
    capacity: int = 50_000
    target_sync: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.5         # linear decay over first 50% of episodes
    warmup: int = 1_000                 # env steps before learning begins
    seed: int = 0
    device: str = "cpu"
    log_every: int = 50


@dataclass
class History:
    episode: list[int] = field(default_factory=list)
    team_value: list[float] = field(default_factory=list)
    team_reward: list[float] = field(default_factory=list)
    jain: list[float] = field(default_factory=list)
    n_resolved: list[int] = field(default_factory=list)
    n_expired: list[int] = field(default_factory=list)
    epsilon: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)


def load_policy(path: str, device: str = "cpu") -> tuple[dict, dict]:
    """Load a saved regime into greedy-ready DQNAgents.

    Returns (agents_by_agency, payload_meta). Used by the comparison script and
    (Phase 5) the Streamlit app for inference-only rollouts."""
    payload = torch.load(path, map_location=device, weights_only=False)
    agents = {}
    for a in AGENCIES:
        ag = DQNAgent(payload["obs_dim"], payload["n_actions"],
                      hidden=tuple(payload["hidden"]), device=device)
        ag.load_state_dict(payload["agents"][a])
        ag.set_epsilon(0.0)
        agents[a] = ag
    return agents, payload


from game_theory.fairness import jains_index as _jains_index  # canonical impl


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.env = DisasterEnv(
            grid=cfg.grid, n_candidates=cfg.n_candidates, horizon=cfg.horizon,
            lambda_coop=cfg.lambda_coop, seed=cfg.seed)
        # lambda-conditioned policies see one extra input feature (the lambda)
        self.input_dim = self.env.obs_dim + (1 if cfg.lambda_conditioned else 0)
        self.agents = {
            a: DQNAgent(self.input_dim, self.env.n_actions, hidden=cfg.hidden,
                        lr=cfg.lr, gamma=cfg.gamma, capacity=cfg.capacity,
                        eps_start=cfg.eps_start, eps_end=cfg.eps_end,
                        batch=cfg.batch, target_sync=cfg.target_sync,
                        device=cfg.device, seed=cfg.seed + i)
            for i, a in enumerate(AGENCIES)}
        # VDN/QMIX learn from a shared buffer of joint transitions.
        self.joint_buffer = JointReplayBuffer(cfg.capacity)
        self._vdn_learn_steps = 0
        self.history = History()
        self._total_steps = 0

        # QMIX: a monotonic mixer over a centralized state (all agents' obs).
        self.mixer = self.target_mixer = self.qmix_opt = None
        if cfg.mode == "qmix":
            n = len(AGENCIES)
            self.mixer = QMixer(n, n * self.input_dim, embed_dim=cfg.mix_embed
                                ).to(cfg.device)
            self.target_mixer = QMixer(n, n * self.input_dim, embed_dim=cfg.mix_embed
                                       ).to(cfg.device)
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            params = itertools.chain(
                *[ag.online.parameters() for ag in self.agents.values()],
                self.mixer.parameters())
            self.qmix_opt = torch.optim.Adam(params, lr=cfg.lr)

    # ------------------------------------------------------------- scheduling
    def _epsilon(self, ep: int) -> float:
        c = self.cfg
        decay_eps = max(1, int(c.episodes * c.eps_decay_frac))
        frac = min(1.0, ep / decay_eps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def _sample_scenario(self, rng: np.random.Generator) -> tuple[float, int]:
        sev = float(rng.uniform(*self.cfg.sev_range))
        pool = int(rng.integers(self.cfg.pool_range[0], self.cfg.pool_range[1] + 1))
        return sev, pool

    def _augment(self, obs: dict, lam: float) -> dict:
        """Append the cooperation lambda to each agent's observation (no-op
        unless the policy is lambda-conditioned)."""
        if not self.cfg.lambda_conditioned:
            return obs
        return {a: np.concatenate([obs[a], np.array([lam], dtype=np.float32)])
                for a in AGENCIES}

    # ------------------------------------------------------------------ train
    def train(self) -> History:
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        for ep in range(c.episodes):
            eps = self._epsilon(ep)
            for ag in self.agents.values():
                ag.set_epsilon(eps)

            sev, pool = self._sample_scenario(rng)
            # lambda-conditioned: randomize lambda per episode so one policy
            # learns the whole competitive<->cooperative spectrum
            ep_lambda = float(rng.uniform(0.0, 1.0)) if c.lambda_conditioned \
                else c.lambda_coop
            obs = self._augment(
                self.env.reset(severity=sev, pool_capacity=pool,
                               lambda_coop=ep_lambda), ep_lambda)
            team_reward = 0.0
            ep_losses: list[float] = []
            done = False
            while not done:
                actions = {a: self.agents[a].act(obs[a]) for a in AGENCIES}
                next_obs, rewards, done, info = self.env.step(actions)
                next_obs = self._augment(next_obs, ep_lambda)
                step_team = sum(rewards[a] for a in AGENCIES)
                team_reward += step_team
                if c.mode in ("vdn", "qmix"):
                    # one joint transition; team reward = sum of per-agent rewards
                    # (lambda already mixed individual/team inside each r_i).
                    self.joint_buffer.push(
                        np.stack([obs[a] for a in AGENCIES]),
                        np.array([actions[a] for a in AGENCIES]),
                        step_team,
                        np.stack([next_obs[a] for a in AGENCIES]),
                        done)
                else:
                    for a in AGENCIES:
                        self.agents[a].push(obs[a], actions[a], rewards[a],
                                            next_obs[a], done)
                self._total_steps += 1
                if self._total_steps >= c.warmup:
                    loss = self._learn()
                    if loss is not None:
                        ep_losses.append(loss)
                obs = next_obs

            m = self.env.episode_metrics()
            self.history.episode.append(ep)
            self.history.team_value.append(m["team_value"])
            self.history.team_reward.append(team_reward)
            self.history.jain.append(_jains_index(m["payoffs"]))
            self.history.n_resolved.append(m["n_resolved"])
            self.history.n_expired.append(m["n_expired"])
            self.history.epsilon.append(eps)
            self.history.loss.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

            if (ep + 1) % c.log_every == 0 or ep == 0:
                w = min(c.log_every, len(self.history.team_value))
                tv = np.mean(self.history.team_value[-w:])
                jn = np.mean(self.history.jain[-w:])
                print(f"ep {ep+1:4d}/{c.episodes}  eps={eps:.2f}  "
                      f"team_value={tv:6.1f}  jain={jn:.3f}  "
                      f"resolved={self.history.n_resolved[-1]:2d}  "
                      f"expired={self.history.n_expired[-1]:2d}")
        return self.history

    # ----------------------------------------------------------- learn switch
    def _learn(self) -> float | None:
        if self.cfg.mode == "independent":
            return self._learn_independent()
        if self.cfg.mode == "vdn":
            return self._learn_vdn()  # Phase 3
        if self.cfg.mode == "qmix":
            return self._learn_qmix()  # Phase 6 stretch
        raise ValueError(f"unknown mode {self.cfg.mode!r}")

    def _learn_independent(self) -> float | None:
        losses = [ag.learn() for ag in self.agents.values()]
        losses = [l for l in losses if l is not None]
        return float(np.mean(losses)) if losses else None

    def _learn_vdn(self) -> float | None:
        """VDN cooperative update (IMPLEMENTATION.md 2.2).

        Q_tot(o,a) = sum_i Q_i(o_i, a_i). Because the decomposition is additive,
        the joint greedy max factorizes: max_a Q_tot = sum_i max_{a_i} Q_i. TD
        target uses the team reward; the single (y - Q_tot)^2 loss backprops
        through all three online nets jointly, but execution stays decentralized
        (each agent still acts by argmax over its own Q_i)."""
        c = self.cfg
        if len(self.joint_buffer) < c.batch:
            return None
        O, A, R, NO, D = self.joint_buffer.sample(c.batch)
        dev = next(iter(self.agents.values())).device
        O = torch.as_tensor(O, device=dev)         # [B, n, obs_dim]
        A = torch.as_tensor(A, device=dev)         # [B, n]
        R = torch.as_tensor(R, device=dev)         # [B]
        NO = torch.as_tensor(NO, device=dev)
        D = torch.as_tensor(D, device=dev)

        q_tot = torch.zeros(c.batch, device=dev)
        next_q_tot = torch.zeros(c.batch, device=dev)
        for i, a in enumerate(AGENCIES):
            ag = self.agents[a]
            q_i = ag.online(O[:, i]).gather(1, A[:, i].unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_q_i = ag.target(NO[:, i]).max(dim=1).values
            q_tot = q_tot + q_i
            next_q_tot = next_q_tot + next_q_i

        target = R + c.gamma * (1.0 - D) * next_q_tot
        loss = F.smooth_l1_loss(q_tot, target.detach())

        for ag in self.agents.values():
            ag.opt.zero_grad()
        loss.backward()
        for ag in self.agents.values():
            nn.utils.clip_grad_norm_(ag.online.parameters(), 10.0)
            ag.opt.step()

        self._vdn_learn_steps += 1
        if self._vdn_learn_steps % c.target_sync == 0:
            for ag in self.agents.values():
                ag.sync_target()
        return float(loss.item())

    def _learn_qmix(self) -> float | None:
        """QMIX update: Q_tot = monotonic_mixer(Q_1..Q_n, state). Monotonicity
        keeps execution decentralized (per-agent argmax). The mixer is trained
        jointly with the agent nets and discarded at inference."""
        c = self.cfg
        if len(self.joint_buffer) < c.batch:
            return None
        O, A, R, NO, D = self.joint_buffer.sample(c.batch)
        dev = next(iter(self.agents.values())).device
        O = torch.as_tensor(O, device=dev)         # [B, n, idim]
        A = torch.as_tensor(A, device=dev)
        R = torch.as_tensor(R, device=dev)
        NO = torch.as_tensor(NO, device=dev)
        D = torch.as_tensor(D, device=dev)
        B, n = c.batch, len(AGENCIES)

        q_list, nq_list = [], []
        for i, a in enumerate(AGENCIES):
            ag = self.agents[a]
            q_list.append(ag.online(O[:, i]).gather(1, A[:, i].unsqueeze(1)).squeeze(1))
            with torch.no_grad():
                nq_list.append(ag.target(NO[:, i]).max(dim=1).values)
        q_agents = torch.stack(q_list, dim=1)      # [B, n]
        nq_agents = torch.stack(nq_list, dim=1)
        state = O.reshape(B, n * self.input_dim)
        nstate = NO.reshape(B, n * self.input_dim)

        q_tot = self.mixer(q_agents, state)
        with torch.no_grad():
            nq_tot = self.target_mixer(nq_agents, nstate)
            target = R + c.gamma * (1.0 - D) * nq_tot
        loss = F.smooth_l1_loss(q_tot, target)

        self.qmix_opt.zero_grad()
        loss.backward()
        params = list(itertools.chain(
            *[ag.online.parameters() for ag in self.agents.values()],
            self.mixer.parameters()))
        nn.utils.clip_grad_norm_(params, 10.0)
        self.qmix_opt.step()

        self._vdn_learn_steps += 1
        if self._vdn_learn_steps % c.target_sync == 0:
            for ag in self.agents.values():
                ag.sync_target()
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return float(loss.item())

    # ------------------------------------------------------------- evaluation
    def evaluate(self, n_episodes: int = 30, severity: float = 0.6,
                 pool: int = 8, greedy: bool = True,
                 seed: int = 10_000, lam: float | None = None) -> dict:
        """Roll out the current (greedy) policy on fixed scenarios for reporting.
        `lam` sets the cooperation level (and the conditioning input) — defaults
        to the config's lambda_coop, or 1.0 for a lambda-conditioned policy."""
        if lam is None:
            lam = 1.0 if self.cfg.lambda_conditioned else self.cfg.lambda_coop
        rng = np.random.default_rng(seed)
        team_values, jains, resolved, expired = [], [], [], []
        for k in range(n_episodes):
            obs = self._augment(
                self.env.reset(severity=severity, pool_capacity=pool,
                               lambda_coop=lam,
                               seed=int(rng.integers(0, 2**31 - 1))), lam)
            done = False
            while not done:
                actions = {a: self.agents[a].act(obs[a], greedy=greedy)
                           for a in AGENCIES}
                obs, _, done, _ = self.env.step(actions)
                obs = self._augment(obs, lam)
            m = self.env.episode_metrics()
            team_values.append(m["team_value"])
            jains.append(_jains_index(m["payoffs"]))
            resolved.append(m["n_resolved"])
            expired.append(m["n_expired"])
        return {
            "team_value_mean": float(np.mean(team_values)),
            "team_value_std": float(np.std(team_values)),
            "jain_mean": float(np.mean(jains)),
            "n_resolved_mean": float(np.mean(resolved)),
            "n_expired_mean": float(np.mean(expired)),
        }

    # ------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        payload = {
            "mode": self.cfg.mode,
            "lambda_coop": self.cfg.lambda_coop,
            "lambda_conditioned": self.cfg.lambda_conditioned,
            "obs_dim": self.input_dim,          # input dim incl. lambda feature
            "raw_obs_dim": self.env.obs_dim,
            "n_actions": self.env.n_actions,
            "n_candidates": self.cfg.n_candidates,
            "grid": self.cfg.grid,
            "horizon": self.cfg.horizon,
            "hidden": list(self.cfg.hidden),
            "agents": {a: self.agents[a].state_dict() for a in AGENCIES},
        }
        torch.save(payload, path)

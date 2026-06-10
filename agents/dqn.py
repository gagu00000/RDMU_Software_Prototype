"""DQN building blocks — IMPLEMENTATION.md section 2.1 / 2.3.

A deliberately small MLP Q-network (in -> 128 -> 128 -> n_actions) so the saved
weights load fast for inference-only use on Streamlit Cloud. One DQNAgent per
agency; the trainer (trainer.py) wires three of them together for CTDE.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    """MLP Q-network: obs_dim -> 128 -> 128 -> n_actions (ReLU)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Uniform experience replay (default capacity 50_000)."""

    def __init__(self, capacity: int = 50_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done) -> None:
        self.buf.append((np.asarray(obs, dtype=np.float32), int(action),
                         float(reward), np.asarray(next_obs, dtype=np.float32),
                         bool(done)))

    def sample(self, batch: int):
        items = random.sample(self.buf, batch)
        obs, act, rew, nobs, done = zip(*items)
        return (np.stack(obs), np.array(act, dtype=np.int64),
                np.array(rew, dtype=np.float32), np.stack(nobs),
                np.array(done, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.buf)


class JointReplayBuffer:
    """Replay of *joint* transitions for VDN (Phase 3).

    Stores one record per env step covering all agents at once:
    (obs_stack [n,obs_dim], actions [n], team_reward, next_obs_stack, done).
    Sampling returns aligned batches so Q_tot = sum_i Q_i can be formed.
    """

    def __init__(self, capacity: int = 50_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, obs_stack, actions, team_reward, next_obs_stack, done) -> None:
        self.buf.append((np.asarray(obs_stack, dtype=np.float32),
                         np.asarray(actions, dtype=np.int64),
                         float(team_reward),
                         np.asarray(next_obs_stack, dtype=np.float32),
                         bool(done)))

    def sample(self, batch: int):
        items = random.sample(self.buf, batch)
        obs, act, rew, nobs, done = zip(*items)
        return (np.stack(obs), np.stack(act),
                np.array(rew, dtype=np.float32), np.stack(nobs),
                np.array(done, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    """One agency's DQN: online + target QNet, optimizer, epsilon-greedy.

    Standard independent DQN (used directly in competitive mode). In VDN mode
    (Phase 3) the trainer drives the nets jointly, but `act` / target sync /
    buffer are reused as-is.
    """

    def __init__(self, obs_dim: int, n_actions: int, *, hidden=(128, 128),
                 lr: float = 1e-3, gamma: float = 0.99, capacity: int = 50_000,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 batch: int = 64, target_sync: int = 200, device: str = "cpu",
                 seed: int | None = None):
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch = batch
        self.target_sync = target_sync
        self.eps = eps_start
        self.eps_start, self.eps_end = eps_start, eps_end
        self._learn_steps = 0
        self._rng = random.Random(seed)

        self.online = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity)

    # ----------------------------------------------------------------- acting
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self._rng.random() < self.eps:
            return self._rng.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            q = self.online(t.unsqueeze(0))
            return int(q.argmax(dim=1).item())

    def set_epsilon(self, eps: float) -> None:
        self.eps = float(eps)

    # --------------------------------------------------------------- learning
    def push(self, obs, action, reward, next_obs, done) -> None:
        self.buffer.push(obs, action, reward, next_obs, done)

    def learn(self) -> float | None:
        """One gradient step of independent DQN. Returns the TD loss, or None
        if the buffer is not yet full enough to sample a batch."""
        if len(self.buffer) < self.batch:
            return None
        obs, act, rew, nobs, done = self.buffer.sample(self.batch)
        obs = torch.as_tensor(obs, device=self.device)
        act = torch.as_tensor(act, device=self.device)
        rew = torch.as_tensor(rew, device=self.device)
        nobs = torch.as_tensor(nobs, device=self.device)
        done = torch.as_tensor(done, device=self.device)

        q = self.online(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(nobs).max(dim=1).values
            target = rew + self.gamma * (1.0 - done) * next_q
        loss = F.smooth_l1_loss(q, target)

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()

        self._learn_steps += 1
        if self._learn_steps % self.target_sync == 0:
            self.sync_target()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # ------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return self.online.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.online.load_state_dict(sd)
        self.target.load_state_dict(sd)

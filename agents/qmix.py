"""QMIX monotonic mixing network — IMPLEMENTATION.md section 2.2 (stretch).

QMIX generalizes VDN: instead of Q_tot = sum_i Q_i it learns a state-dependent,
*monotonically increasing* combination of the per-agent Q's,

    Q_tot = f_state(Q_1, ..., Q_n),   with   dQ_tot / dQ_i >= 0.

Monotonicity (enforced by non-negative mixing weights produced by hypernetworks
from the global state) guarantees that the joint argmax equals the per-agent
argmax, so execution stays decentralized while training is centralized (CTDE).
Only the per-agent nets are needed at inference — the mixer is training-only, so
saved QMIX models load exactly like VDN models.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32,
                 hyper_hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        # hypernetworks: global state -> (non-negative) mixing weights + biases
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, n_agents * embed_dim))
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """agent_qs: [B, n_agents] (chosen-action Q per agent); state: [B, state_dim].
        Returns Q_tot: [B]."""
        B = agent_qs.size(0)
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.view(B, 1, self.n_agents), w1) + b1)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        y = torch.bmm(hidden, w2) + b2          # [B, 1, 1]
        return y.view(B)

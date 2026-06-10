"""Disaster Response Coordination Simulator — Markov-game environment.

Implements PLAN.md section 4 and IMPLEMENTATION.md section 1: a 3-agent
(medical / rescue / logistics) Markov game on an N x N grid. Agents use a
task-selection abstraction (commit to a candidate incident; travel time is
derived from distance) rather than per-cell movement, which keeps the action
space tiny while staying fully visualizable.

Phase 1 scope: grid, incident spawning + interdependence state machine, a
shared contested resource pool with greedy allocation, step/reset, a render
hook, and episode metrics. The game-theory allocation layer (Nash bargaining /
Shapley) is wired in at Phase 4 by overriding `allocate_pool`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, hypot

import numpy as np

# --- agencies (order is fixed; defines observation/action dict ordering) ----
AGENCIES = ("medical", "rescue", "logistics")

# --- incident types -> required agency sequence (the interdependence) -------
# An agency may act on an incident only if it owns the current stage; the prior
# stage being complete is implied by the stage index advancing.
STAGE_SEQUENCES: dict[str, tuple[str, ...]] = {
    "TRAPPED": ("logistics", "rescue", "medical"),
    "INJURED": ("medical",),
    "BLOCKED": ("logistics",),
    "STRANDED": ("logistics", "medical"),
}
INCIDENT_TYPES = tuple(STAGE_SEQUENCES.keys())

# Shared-pool units required to perform a stage, keyed by the acting agency.
# This is what makes the pool contested: simultaneous stages compete for units.
POOL_REQ: dict[str, int] = {"logistics": 2, "rescue": 1, "medical": 1}

# --- tunables (mirrors IMPLEMENTATION.md section 2.3 / 1.5) ------------------
BASE_VALUE = 10.0      # incident value = severity * BASE_VALUE on resolution
STEP_PENALTY = 0.05    # small per-step cost -> rewards speed
EXPIRE_PENALTY = 5.0   # team-shared penalty per expired high-severity incident
HIGH_SEVERITY = 3      # severity counted as "high" for the expire penalty
TRAVEL_SPEED = 5.0     # grid units per step -> travel_time = ceil(dist/speed)
AGENCY_CAPACITY = {"medical": 2, "rescue": 2, "logistics": 2}  # simultaneous tasks
SPAWN_BASE = 1.2       # mean new incidents/step at severity=1.0 (Poisson rate)
MAX_ACTIVE = 24        # safety cap on concurrently active incidents


@dataclass
class Incident:
    id: int
    x: int
    y: int
    severity: int          # 1..3
    type: str
    spawn_step: int
    deadline: int
    stage: int = 0         # index into STAGE_SEQUENCES[type]
    status: str = "active"  # active | resolved | expired
    resolve_step: int | None = None

    @property
    def sequence(self) -> tuple[str, ...]:
        return STAGE_SEQUENCES[self.type]

    @property
    def owner(self) -> str | None:
        """Agency that owns the current stage, or None if no stage pending."""
        if self.status != "active" or self.stage >= len(self.sequence):
            return None
        return self.sequence[self.stage]

    @property
    def n_stages(self) -> int:
        return len(self.sequence)


@dataclass
class Commitment:
    agency: str
    incident_id: int
    travel_remaining: int   # steps left until the unit reaches the incident


# Per-agent observation layout (IMPLEMENTATION.md 1.3):
#   [own_free_capacity_norm, own_committed_norm, shared_pool_level_norm,
#    K * (dist_norm, severity_norm, stage_onehot(4), waiting_norm, teammate)]
PREFIX_DIM = 3
PER_CANDIDATE_DIM = 8


class DisasterEnv:
    """Gym-style multi-agent (Markov game) disaster-response environment."""

    metadata = {"agencies": AGENCIES}

    def __init__(self, grid: int = 10, n_candidates: int = 5, horizon: int = 60,
                 lambda_coop: float = 0.0, severity: float = 0.5,
                 pool_capacity: int = 8, seed: int | None = None,
                 pool_allocator=None):
        # pool_allocator: optional callable(demands, ready, env) -> grants dict.
        # Default None -> greedy severity-priority. The Phase 4 game-theory layer
        # injects a Nash-bargaining / Shapley allocator here.
        self._pool_allocator = pool_allocator
        self.grid = grid
        self.K = n_candidates
        self.horizon = horizon
        self.lambda_coop = float(lambda_coop)
        self.severity = float(severity)
        self.pool_capacity = int(pool_capacity)
        self.obs_dim = PREFIX_DIM + self.K * PER_CANDIDATE_DIM
        self.n_actions = self.K + 1  # K commits + HOLD
        # incidents spawn over most of the horizon, then taper so the disaster
        # can actually be cleared near the end (when early termination applies)
        self.spawn_cutoff = int(0.75 * horizon)

        # agency depots (distance from depot -> travel time)
        c = grid - 1
        self.depots = {"medical": (0, 0), "rescue": (c, 0), "logistics": (0, c)}

        self._rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, severity: float | None = None, pool_capacity: int | None = None,
              lambda_coop: float | None = None, seed: int | None = None) -> dict:
        """Reset the episode. Optional overrides support domain randomization
        (IMPLEMENTATION.md 1.6): the trainer samples severity / pool capacity
        per episode so policies generalize across slider settings."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if severity is not None:
            self.severity = float(severity)
        if pool_capacity is not None:
            self.pool_capacity = int(pool_capacity)
        if lambda_coop is not None:
            self.lambda_coop = float(lambda_coop)

        self.t = 0
        self._next_id = 0
        self.incidents: dict[int, Incident] = {}
        self.commitments: dict[str, list[Commitment]] = {a: [] for a in AGENCIES}
        self.pool_level = self.pool_capacity

        # metrics bookkeeping
        self.payoffs = {a: 0.0 for a in AGENCIES}            # value credited per agency
        self._resolutions: list[tuple[int, int]] = []        # (response_time, severity)
        self._resolved_log: list[dict] = []                  # type/value/severity per resolved incident
        self._n_expired = 0                                   # cumulative (survives pruning)
        self._usage_log: dict[str, list[float]] = {a: [] for a in AGENCIES}
        self._last_demands: dict[str, int] = {a: 0 for a in AGENCIES}
        self._last_grants: dict[str, int] = {a: 0 for a in AGENCIES}

        self._spawn_incidents()  # seed the map with an initial wave
        self._candidates: dict[str, list[int]] = {a: [] for a in AGENCIES}
        return self._build_observations()

    # ------------------------------------------------------------------- step
    def step(self, actions: dict[str, int]):
        """Advance one step.

        Returns (obs, rewards, done, info). `info` carries this step's demands,
        grants, resolutions and expirations for the GT layer and the renderer.
        """
        self.t += 1

        # 1) apply actions -> new commitments (task selection)
        for agency in AGENCIES:
            a = int(actions.get(agency, self.K))
            if a == self.K or a < 0 or a >= self.K:
                continue  # HOLD / invalid index
            cands = self._candidates[agency]
            if a >= len(cands):
                continue  # no candidate at that slot
            inc_id = cands[a]
            if self._free_capacity(agency) <= 0:
                continue
            if any(c.incident_id == inc_id for c in self.commitments[agency]):
                continue  # already committed to this incident
            inc = self.incidents.get(inc_id)
            if inc is None or inc.owner != agency:
                continue
            dist = self._depot_dist(agency, inc)
            self.commitments[agency].append(
                Commitment(agency, inc_id, travel_remaining=ceil(dist / TRAVEL_SPEED)))

        # 2) advance travel; collect this step's pool demands from arrived units
        demands: dict[str, int] = {a: 0 for a in AGENCIES}
        ready: list[Commitment] = []  # arrived units awaiting pool units
        for agency in AGENCIES:
            for c in self.commitments[agency]:
                if c.travel_remaining > 0:
                    c.travel_remaining -= 1
                if c.travel_remaining == 0:
                    inc = self.incidents.get(c.incident_id)
                    if inc is None or inc.owner != agency:
                        continue  # incident gone / stage taken by handoff race
                    demands[agency] += POOL_REQ[agency]
                    ready.append(c)
        self._last_demands = demands

        # 3) allocate the contested pool (Phase 1: greedy by severity)
        grants = self.allocate_pool(demands, ready)
        self._last_grants = grants

        # 4) perform stages for funded units; resolve / advance incidents
        rewards_individual = {a: 0.0 for a in AGENCIES}
        team_value = 0.0
        budget = dict(grants)
        resolved_info: list[dict] = []
        completed_ids: set[int] = set()
        n_handoff = 0   # non-final stage completions (an agency enabling a teammate)
        n_final = 0     # final-stage completions (incident resolved)
        # severity-priority order so scarce units serve the worst incidents first
        ready.sort(key=lambda c: -self._sev(c.incident_id))
        for c in ready:
            inc = self.incidents.get(c.incident_id)
            if inc is None or inc.owner != c.agency:
                continue
            req = POOL_REQ[c.agency]
            if budget[c.agency] < req:
                continue  # denied units -> unit waits (delay), commitment kept
            budget[c.agency] -= req
            inc.stage += 1
            completed_ids.add(inc.id)
            # remove the fulfilled commitment
            self.commitments[c.agency] = [
                x for x in self.commitments[c.agency] if x is not c]
            # Each completed stage earns its agency a proportional share of the
            # incident value. This credits enabler roles (logistics route-clear,
            # rescue extract) — otherwise only the final agency would ever score
            # under competitive lambda=0, and Shapley/fairness would mislabel
            # enablers as non-contributors. Stage shares sum to the full value.
            full_value = inc.severity * BASE_VALUE
            stage_share = full_value / inc.n_stages
            rewards_individual[c.agency] += stage_share
            self.payoffs[c.agency] += stage_share
            if inc.stage >= inc.n_stages:  # final stage -> incident resolved
                n_final += 1
                inc.status = "resolved"
                inc.resolve_step = self.t
                team_value += full_value
                self._resolutions.append((self.t - inc.spawn_step, inc.severity))
                self._resolved_log.append({"type": inc.type, "value": full_value,
                                           "severity": inc.severity})
                resolved_info.append({"id": inc.id, "agency": c.agency,
                                      "value": full_value, "severity": inc.severity})
            else:                          # handoff: enabled the next agency
                n_handoff += 1

        # 5) expire overdue incidents (stress / scarcity pressure)
        expired_high = 0
        expired_info: list[dict] = []
        for inc in self.incidents.values():
            if inc.status == "active" and self.t > inc.deadline:
                inc.status = "expired"
                self._n_expired += 1
                expired_info.append({"id": inc.id, "severity": inc.severity})
                if inc.severity >= HIGH_SEVERITY:
                    expired_high += 1
            # drop commitments pointing at dead incidents
        self._drop_dead_commitments()

        # 6) rewards: r_i = (1-λ)·indiv_i + λ·team − step − expire (team-shared)
        lam = self.lambda_coop
        rewards = {}
        for a in AGENCIES:
            rewards[a] = ((1 - lam) * rewards_individual[a]
                          + lam * team_value
                          - STEP_PENALTY
                          - EXPIRE_PENALTY * expired_high)

        # 7) utilization snapshot
        for a in AGENCIES:
            self._usage_log[a].append(self._committed(a) / AGENCY_CAPACITY[a])

        # 8) spawn next wave + rebuild observations
        self._spawn_incidents()
        self._prune_resolved()
        obs = self._build_observations()

        # end at the horizon, or once spawning has stopped and the backlog is
        # cleared — never in the early/mid episode just because a Poisson draw
        # momentarily left no active incidents
        done = self.t >= self.horizon or (self.t > self.spawn_cutoff
                                          and not self._has_active())
        info = {
            "step": self.t,
            "demands": demands,
            "grants": grants,
            "resolved": resolved_info,
            "expired": expired_info,
            "team_value": team_value,
            "expired_high": expired_high,
            "handoffs": n_handoff,
            "finals": n_final,
            "pool_level": self.pool_level,
        }
        return obs, rewards, done, info

    # ---------------------------------------------------- pool allocation hook
    def set_pool_allocator(self, allocator) -> None:
        """Install a pool-allocation strategy: callable(demands, ready, env) ->
        grants dict. Pass None to restore the greedy baseline."""
        self._pool_allocator = allocator

    def allocate_pool(self, demands: dict[str, int],
                      ready: list[Commitment]) -> dict[str, int]:
        """Dispatch to the injected allocator, else the greedy baseline."""
        if self._pool_allocator is not None:
            return self._pool_allocator(demands, ready, self)
        return self._greedy_allocate(demands, ready)

    def _greedy_allocate(self, demands: dict[str, int],
                         ready: list[Commitment]) -> dict[str, int]:
        """Greedy, severity-priority allocation of the shared pool — the
        competitive / self-interested baseline. Returns units granted per agency
        (<= demand, sum <= pool_level)."""
        grants = {a: 0 for a in AGENCIES}
        remaining = self.pool_level
        # serve highest-severity arrived units first; ties by spawn order
        order = sorted(
            ready,
            key=lambda c: (-self._sev(c.incident_id), self._spawn(c.incident_id)))
        for c in order:
            req = POOL_REQ[c.agency]
            if remaining >= req:
                grants[c.agency] += req
                remaining -= req
        return grants

    def pending_demands(self) -> dict[str, int]:
        """Pool demand recorded on the most recent step (for the GT layer)."""
        return dict(self._last_demands)

    # --------------------------------------------------------------- spawning
    def _spawn_incidents(self) -> None:
        if self.t > self.spawn_cutoff:
            return  # spawning tapers off so the backlog can be cleared
        n_active = sum(1 for i in self.incidents.values() if i.status == "active")
        rate = SPAWN_BASE * self.severity
        n_new = int(self._rng.poisson(rate))
        n_new = min(n_new, MAX_ACTIVE - n_active)
        # weight severity toward 3 as the disaster worsens
        s = self.severity
        sev_p = np.array([1 - 0.6 * s, 0.4, 0.2 + 0.6 * s])
        sev_p = sev_p / sev_p.sum()
        for _ in range(max(0, n_new)):
            x = int(self._rng.integers(0, self.grid))
            y = int(self._rng.integers(0, self.grid))
            itype = str(self._rng.choice(INCIDENT_TYPES))
            sev = int(self._rng.choice([1, 2, 3], p=sev_p))
            # severe incidents get tighter deadlines -> more pressure
            deadline = self.t + max(8, 25 - 5 * sev)
            self.incidents[self._next_id] = Incident(
                id=self._next_id, x=x, y=y, severity=sev, type=itype,
                spawn_step=self.t, deadline=deadline)
            self._next_id += 1

    # -------------------------------------------------------- observation build
    def _build_observations(self) -> dict[str, np.ndarray]:
        obs = {}
        for agency in AGENCIES:
            cand = self._legal_candidates(agency)
            self._candidates[agency] = [c.id for c in cand]
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[0] = self._free_capacity(agency) / AGENCY_CAPACITY[agency]
            vec[1] = self._committed(agency) / AGENCY_CAPACITY[agency]
            vec[2] = self.pool_level / max(1, self.pool_capacity)
            for j, inc in enumerate(cand[: self.K]):
                base = PREFIX_DIM + j * PER_CANDIDATE_DIM
                dist = self._depot_dist(agency, inc)
                vec[base + 0] = dist / (self.grid * 1.4142)
                vec[base + 1] = inc.severity / 3.0
                stage_oh = np.zeros(4, dtype=np.float32)
                stage_oh[min(inc.stage, 3)] = 1.0
                vec[base + 2: base + 6] = stage_oh
                vec[base + 6] = min((self.t - inc.spawn_step) / self.horizon, 1.0)
                vec[base + 7] = 1.0 if self._teammate_assigned(inc.id) else 0.0
            obs[agency] = vec
        return obs

    def _legal_candidates(self, agency: str) -> list[Incident]:
        """Active incidents this agency may legally act on now, nearest first.

        Incidents this agency is already committed to are excluded so that its
        remaining free units see the *next* best targets — otherwise a greedy
        policy (single action head, capacity > 1) re-picks the same incident
        every step and never deploys its second unit."""
        own = {c.incident_id for c in self.commitments[agency]}
        legal = [i for i in self.incidents.values()
                 if i.status == "active" and i.owner == agency and i.id not in own]
        legal.sort(key=lambda i: self._depot_dist(agency, i))
        return legal

    # ----------------------------------------------------------------- helpers
    def _depot_dist(self, agency: str, inc: Incident) -> float:
        dx, dy = self.depots[agency]
        return hypot(inc.x - dx, inc.y - dy)

    def _free_capacity(self, agency: str) -> int:
        return AGENCY_CAPACITY[agency] - self._committed(agency)

    def _committed(self, agency: str) -> int:
        return len(self.commitments[agency])

    def _teammate_assigned(self, inc_id: int) -> bool:
        return any(any(c.incident_id == inc_id for c in self.commitments[a])
                   for a in AGENCIES)

    def _sev(self, inc_id: int) -> int:
        inc = self.incidents.get(inc_id)
        return inc.severity if inc else 0

    def _spawn(self, inc_id: int) -> int:
        inc = self.incidents.get(inc_id)
        return inc.spawn_step if inc else 0

    def _has_active(self) -> bool:
        return any(i.status == "active" for i in self.incidents.values())

    def _drop_dead_commitments(self) -> None:
        for a in AGENCIES:
            self.commitments[a] = [
                c for c in self.commitments[a]
                if self.incidents.get(c.incident_id) is not None
                and self.incidents[c.incident_id].status == "active"
                and self.incidents[c.incident_id].owner == a]

    def _prune_resolved(self) -> None:
        # keep resolved/expired briefly for rendering, but cap memory growth
        if len(self.incidents) > 4 * MAX_ACTIVE:
            keep = {k: v for k, v in self.incidents.items() if v.status == "active"}
            self.incidents = keep

    # -------------------------------------------------------------- render hook
    def render_state(self) -> dict:
        """Serializable snapshot for the Streamlit grid map."""
        return {
            "step": self.t,
            "grid": self.grid,
            "pool_level": self.pool_level,
            "pool_capacity": self.pool_capacity,
            "depots": dict(self.depots),
            "incidents": [
                {"id": i.id, "x": i.x, "y": i.y, "severity": i.severity,
                 "type": i.type, "stage": i.stage, "n_stages": i.n_stages,
                 "owner": i.owner, "status": i.status}
                for i in self.incidents.values()],
            "commitments": {
                a: [{"incident_id": c.incident_id,
                     "travel_remaining": c.travel_remaining,
                     "units": self._last_grants.get(a, 0)}
                    for c in self.commitments[a]]
                for a in AGENCIES},
            "demands": dict(self._last_demands),
            "grants": dict(self._last_grants),
        }

    # ----------------------------------------------------------------- metrics
    def episode_metrics(self) -> dict:
        """Response time (overall + per severity), utilization, payoffs."""
        rt_all = [rt for rt, _ in self._resolutions]
        per_sev: dict[int, list[int]] = {1: [], 2: [], 3: []}
        for rt, sev in self._resolutions:
            per_sev.setdefault(sev, []).append(rt)
        mean_rt = {
            "overall": float(np.mean(rt_all)) if rt_all else None,
            "by_severity": {s: (float(np.mean(v)) if v else None)
                            for s, v in sorted(per_sev.items())},
        }
        utilization = {
            a: (float(np.mean(self._usage_log[a])) if self._usage_log[a] else 0.0)
            for a in AGENCIES}
        # team_value = value of fully-resolved incidents; payoffs = per-agency
        # credited value (sums to resolved + partial credit of expired incidents).
        team_value = float(sum(sev * BASE_VALUE for _, sev in self._resolutions))
        return {
            "mean_response_time": mean_rt,
            "utilization": utilization,
            "payoffs": dict(self.payoffs),
            "team_value": team_value,
            "n_resolved": len(self._resolutions),
            "n_expired": self._n_expired,
            "resolutions": list(self._resolutions),
            "resolved_log": list(self._resolved_log),
        }

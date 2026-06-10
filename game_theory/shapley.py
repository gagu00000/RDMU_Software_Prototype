"""Exact Shapley value over the 3 agencies — IMPLEMENTATION.md section 3.2.

With n=3 there are only 8 coalitions, so the Shapley value is computed EXACTLY
(no Monte Carlo). Two uses:
  (a) payoff distribution (Output C): each agency's fair credit of the team
      outcome, accounting for interdependence — an incident's value is shared
      among exactly the agencies its type requires (a TRAPPED victim credits
      logistics + rescue + medical; an INJURED one credits medical alone).
  (b) an alternative fair split of the shared pool (units ~ phi_i).

The characteristic function v(S) is the value coalition S can produce on its
own; Shapley then satisfies efficiency: sum_i phi_i = v(N) (the team value).
(For many agents one would Monte-Carlo sample permutations — noted in the PPT.)
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np

AGENCIES = ("medical", "rescue", "logistics")


def coalition_value(S, snapshot: dict) -> float:
    """Team value coalition S can produce from the snapshot.

    snapshot = {"capacity": C or None, "tasks": [{"agencies": set, "cost": int,
    "value": float}, ...]}. A task is available to S only if all agencies it
    requires are in S. With a finite capacity this is a tiny 0/1 knapsack over
    pool cost; with capacity None all available tasks are counted."""
    S = set(S)
    avail = [t for t in snapshot["tasks"] if set(t["agencies"]) <= S]
    cap = snapshot.get("capacity")
    if cap is None:
        return float(sum(t["value"] for t in avail))
    cap = int(cap)
    dp = np.zeros(cap + 1)
    for t in avail:
        cost, val = int(t["cost"]), float(t["value"])
        if cost <= 0:
            dp += val
            continue
        for c in range(cap, cost - 1, -1):
            dp[c] = max(dp[c], dp[c - cost] + val)
    return float(dp[cap])


def shapley_values(snapshot: dict) -> dict[str, float]:
    """Exact Shapley value per agency (enumerates all 8 coalitions)."""
    n = len(AGENCIES)
    phi = {a: 0.0 for a in AGENCIES}
    for a in AGENCIES:
        others = [x for x in AGENCIES if x != a]
        for r in range(len(others) + 1):
            for S in combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                phi[a] += w * (coalition_value(set(S) | {a}, snapshot)
                               - coalition_value(set(S), snapshot))
    return phi


# --- snapshot builders -----------------------------------------------------

def episode_snapshot(resolved_log: list[dict]) -> dict:
    """Build the payoff-distribution snapshot from an episode's resolved
    incidents. Each incident credits exactly the agencies its type requires."""
    from env.disaster_env import STAGE_SEQUENCES
    tasks = [{"agencies": frozenset(STAGE_SEQUENCES[r["type"]]),
              "cost": 0, "value": r["value"]} for r in resolved_log]
    return {"capacity": None, "tasks": tasks}


def step_snapshot(ready, env) -> dict:
    """Per-step snapshot of the pool contention: one task per waiting unit,
    requiring its owning agency, costing POOL_REQ, valued by severity."""
    from env.disaster_env import POOL_REQ
    tasks = []
    for c in ready:
        inc = env.incidents.get(c.incident_id)
        if inc is not None:
            tasks.append({"agencies": frozenset({c.agency}),
                          "cost": POOL_REQ[c.agency], "value": float(inc.severity)})
    return {"capacity": int(env.pool_level), "tasks": tasks}


# --- Shapley-proportional pool split (alternative cooperative allocator) ----

def shapley_allocator(demands: dict[str, int], ready, env) -> dict[str, int]:
    """Allocate the shared pool with units proportional to each agency's Shapley
    credit of this step's contention. An alternative to nash bargaining."""
    dem = np.array([demands.get(a, 0) for a in AGENCIES], dtype=float)
    if dem.sum() <= 0:
        return {a: 0 for a in AGENCIES}
    phi = shapley_values(step_snapshot(ready, env))
    share = np.array([max(phi[a], 0.0) for a in AGENCIES])
    cap = int(min(env.pool_level, dem.sum()))
    if share.sum() <= 0:
        x = np.minimum(dem, cap / len(AGENCIES))
    else:
        x = np.minimum(dem, share / share.sum() * cap)
    # largest-remainder integerization within demand and capacity
    floor = np.minimum(np.floor(x), dem).astype(int)
    rem = cap - int(floor.sum())
    for i in np.argsort(-(x - floor)):
        if rem <= 0:
            break
        if floor[i] < dem[i]:
            floor[i] += 1
            rem -= 1
    return {a: int(floor[i]) for i, a in enumerate(AGENCIES)}

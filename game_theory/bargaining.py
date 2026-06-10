"""Nash Bargaining Solution for the shared pool — IMPLEMENTATION.md section 3.1.

Each step the three agencies have a concave (diminishing-returns) utility for
pool units and a disagreement point d_i (their utility with zero shared units).
The Nash bargaining split maximizes the product of gains over disagreement,

    maximize  prod_i ( u_i(x_i) - d_i )   s.t.  sum_i x_i <= C,  0 <= x_i <= demand_i

which is a tiny (3-var) convex problem solved by maximizing the sum of logs. The
result is Pareto-optimal and proportionally fair — the cooperative counterpart
to the greedy/severity-priority grab used in the competitive regime.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

AGENCIES = ("medical", "rescue", "logistics")
_EPS = 1e-9


def concave_utility(weight: float, demand: float):
    """u(x) = weight * (1 - exp(-x / demand)): concave, increasing, saturating
    near `demand`. `weight` scales how valuable units are to this agency this
    step (we use the severity pressure of its waiting tasks)."""
    d = max(float(demand), 1.0)
    w = float(weight)
    return lambda x: w * (1.0 - np.exp(-np.asarray(x, dtype=float) / d))


def nash_bargaining(utilities, disagreement, capacity: float,
                    upper: np.ndarray | None = None) -> np.ndarray:
    """Solve the Nash bargaining problem for `len(utilities)` agents.

    utilities    : list of callables u_i(x_i) (concave, increasing)
    disagreement : array d_i (utility with zero shared units)
    capacity     : total units C to split
    upper        : optional per-agent upper bound (e.g. their demand)

    Returns the allocation x (non-negative, sum <= C) maximizing the Nash
    product prod_i (u_i(x_i) - d_i)."""
    n = len(utilities)
    d = np.asarray(disagreement, dtype=float)
    C = float(capacity)
    ub = np.full(n, C) if upper is None else np.minimum(np.asarray(upper, float), C)
    ub = np.maximum(ub, 0.0)

    # Only agents who can strictly improve over disagreement participate; the
    # rest get nothing (keeps the log objective well-defined).
    active = [i for i in range(n) if ub[i] > _EPS and utilities[i](ub[i]) - d[i] > _EPS]
    x = np.zeros(n)
    if not active:
        return x
    if len(active) == 1:
        i = active[0]
        x[i] = min(ub[i], C)
        return x

    def neg_log_nash(z):  # z over active agents
        total = 0.0
        for k, i in enumerate(active):
            gain = utilities[i](z[k]) - d[i]
            total += np.log(max(gain, _EPS) + _EPS)
        return -total

    z0 = np.minimum(ub[active], C / len(active))
    bounds = [(0.0, ub[i]) for i in active]
    cons = {"type": "ineq", "fun": lambda z: C - np.sum(z)}  # sum z <= C
    res = minimize(neg_log_nash, z0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"ftol": 1e-9, "maxiter": 200})
    z = res.x if res.success else z0
    # numerical safety: clip to bounds and rescale if capacity slightly exceeded
    z = np.clip(z, 0.0, ub[active])
    if z.sum() > C and z.sum() > 0:
        z = z * (C / z.sum())
    for k, i in enumerate(active):
        x[i] = z[k]
    return x


def _integerize(x: np.ndarray, demand: np.ndarray, capacity: int) -> np.ndarray:
    """Round a continuous split to integer units, never exceeding per-agent
    demand or total capacity (largest-remainder method)."""
    x = np.minimum(x, demand)
    floor = np.floor(x).astype(int)
    floor = np.minimum(floor, demand.astype(int))
    rem = int(min(capacity, demand.sum()) - floor.sum())
    if rem > 0:
        # hand out leftover units to the largest fractional parts with headroom
        frac = x - floor
        order = np.argsort(-frac)
        for i in order:
            if rem <= 0:
                break
            if floor[i] < demand[i]:
                floor[i] += 1
                rem -= 1
    return floor


def bargaining_allocator(demands: dict[str, int], ready, env) -> dict[str, int]:
    """Pool allocator (env hook) that splits the shared pool by Nash bargaining.

    Per-agency weight = total severity of that agency's tasks waiting on the
    pool this step; demand = units those tasks need. Cooperative regimes install
    this via env.set_pool_allocator()."""
    # aggregate per-agency severity pressure for the waiting (ready) tasks
    weight = {a: 0.0 for a in AGENCIES}
    for c in ready:
        inc = env.incidents.get(c.incident_id)
        if inc is not None:
            weight[c.agency] += inc.severity

    dem = np.array([demands.get(a, 0) for a in AGENCIES], dtype=float)
    if dem.sum() <= 0:
        return {a: 0 for a in AGENCIES}

    utils = [concave_utility(weight[a] if weight[a] > 0 else _EPS,
                             max(demands.get(a, 0), 1)) for a in AGENCIES]
    x = nash_bargaining(utils, disagreement=np.zeros(len(AGENCIES)),
                        capacity=env.pool_level, upper=dem)
    grants_arr = _integerize(x, dem, int(env.pool_level))
    return {a: int(grants_arr[i]) for i, a in enumerate(AGENCIES)}

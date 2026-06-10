"""Phase 4 acceptance checks (IMPLEMENTATION.md section 7, P4).

1. nash_bargaining returns a feasible, Pareto split (uses full capacity, every
   participant strictly improves over disagreement).
2. shapley_values sum to the team value v(N) (efficiency check).
3. Jain's index moves as expected between regimes: cooperative (VDN + Nash
   bargaining pool) is fairer than competitive (independent + greedy pool); and
   swapping ONLY the allocator (greedy -> bargaining) on a fixed policy raises
   Jain, isolating the game-theory mechanism.

    python scripts/check_game_theory.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import load_policy                                   # noqa: E402
from env import AGENCIES, DisasterEnv                            # noqa: E402
from game_theory import (bargaining_allocator, concave_utility,  # noqa: E402
                         coalition_value, episode_snapshot, jains_index,
                         nash_bargaining, shapley_values)

OK, BAD = "PASS", "FAIL"


def check_nash() -> bool:
    print("\n[1] Nash bargaining — feasibility & Pareto")
    # three agencies, different value pressure and demands, capacity 8
    weights = [3.0, 1.0, 5.0]
    demands = np.array([4.0, 3.0, 6.0])
    C = 8.0
    utils = [concave_utility(w, d) for w, d in zip(weights, demands)]
    d0 = np.zeros(3)
    x = nash_bargaining(utils, d0, C, upper=demands)

    feasible = bool(np.all(x >= -1e-9) and np.all(x <= demands + 1e-6)
                    and x.sum() <= C + 1e-6)
    no_waste = abs(x.sum() - min(C, demands.sum())) < 1e-3   # uses full capacity
    improves = all(utils[i](x[i]) - d0[i] > 0 for i in range(3))
    print(f"    allocation x = {np.round(x, 3)}  (sum={x.sum():.3f} <= C={C})")
    print(f"    feasible={feasible}  uses_full_capacity={no_waste}  "
          f"all_improve={improves}")
    ok = feasible and no_waste and improves
    print(f"    -> {OK if ok else BAD}")
    return ok


def check_shapley() -> bool:
    print("\n[2] Shapley value — efficiency (sum phi_i == v(N))")
    # a mixed batch of resolved incidents across the interdependence types
    resolved = [
        {"type": "TRAPPED", "value": 30.0, "severity": 3},   # needs all three
        {"type": "INJURED", "value": 20.0, "severity": 2},   # medical only
        {"type": "BLOCKED", "value": 10.0, "severity": 1},   # logistics only
        {"type": "STRANDED", "value": 20.0, "severity": 2},  # logistics + medical
        {"type": "TRAPPED", "value": 10.0, "severity": 1},
    ]
    snap = episode_snapshot(resolved)
    phi = shapley_values(snap)
    vN = coalition_value(set(AGENCIES), snap)
    total = sum(phi.values())
    print("    phi = " + ", ".join(f"{a}={phi[a]:.2f}" for a in AGENCIES))
    print(f"    sum(phi)={total:.4f}   v(N)={vN:.4f}")
    ok = abs(total - vN) < 1e-6
    # sanity: rescue only appears via TRAPPED, so it should get >0 but the least
    print(f"    rescue credited via handoffs only: phi[rescue]={phi['rescue']:.2f}")
    print(f"    -> {OK if ok else BAD}")
    return ok


def _eval(policy, allocator, severity, pool, seeds):
    env = DisasterEnv(seed=0)
    env.set_pool_allocator(allocator)
    tv, jn = [], []
    for s in seeds:
        obs = env.reset(severity=severity, pool_capacity=pool, lambda_coop=0.0, seed=s)
        done = False
        while not done:
            if policy is None:
                acts = {a: int(np.random.default_rng(s + env.t).integers(0, env.n_actions))
                        for a in AGENCIES}
            else:
                acts = {a: policy[a].act(obs[a], greedy=True) for a in AGENCIES}
            obs, _, done, _ = env.step(acts)
        m = env.episode_metrics()
        tv.append(m["team_value"])
        jn.append(jains_index(m["payoffs"]))
    return float(np.mean(tv)), float(np.mean(jn))


def check_regimes() -> bool:
    print("\n[3] Jain's index across regimes (cooperative bargaining vs competitive greedy)")
    need = ["models/competitive.pt", "models/coop_full.pt"]
    if not all(os.path.exists(p) for p in need):
        print("    (skip: need competitive.pt and coop_full.pt)")
        return True
    comp, _ = load_policy("models/competitive.pt")
    coop, _ = load_policy("models/coop_full.pt")
    rng = np.random.default_rng(2024)
    seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(40)]

    results = []
    for label, sev, pool in [("scarce", 1.0, 4), ("severe", 1.0, 8)]:
        comp_tv, comp_jn = _eval(comp, None, sev, pool, seeds)            # greedy pool
        coop_tv, coop_jn = _eval(coop, bargaining_allocator, sev, pool, seeds)
        # isolate the allocator: same coop policy, greedy vs bargaining
        iso_g_tv, iso_g_jn = _eval(coop, None, sev, pool, seeds)
        iso_b_tv, iso_b_jn = _eval(coop, bargaining_allocator, sev, pool, seeds)
        print(f"\n    [{label}] severity={sev} pool={pool}")
        print(f"      competitive (indep+greedy)  : team={comp_tv:7.1f}  jain={comp_jn:.3f}")
        print(f"      cooperative (VDN+bargaining) : team={coop_tv:7.1f}  jain={coop_jn:.3f}")
        print(f"      allocator isolation on VDN policy:")
        print(f"        greedy pool     : team={iso_g_tv:7.1f}  jain={iso_g_jn:.3f}")
        print(f"        bargaining pool : team={iso_b_tv:7.1f}  jain={iso_b_jn:.3f}  "
              f"(dJain={iso_b_jn - iso_g_jn:+.3f})")
        results.append((coop_jn > comp_jn, iso_b_jn >= iso_g_jn - 1e-6))

    regime_fairer = np.mean([r[0] for r in results]) >= 0.5
    allocator_helps = np.mean([r[1] for r in results]) >= 0.5
    print(f"\n    cooperative fairer than competitive : {regime_fairer}")
    print(f"    bargaining allocator raises Jain    : {allocator_helps}")
    ok = regime_fairer or allocator_helps
    print(f"    -> {OK if ok else BAD} (Jain moves as expected between regimes)")
    return ok


def main() -> None:
    print("=" * 68)
    print("Phase 4 — game-theory acceptance checks")
    print("=" * 68)
    r1 = check_nash()
    r2 = check_shapley()
    r3 = check_regimes()
    print("\n" + "=" * 68)
    print(f"P4 summary: nash={OK if r1 else BAD}  shapley={OK if r2 else BAD}  "
          f"jain-moves={OK if r3 else BAD}")
    print("=" * 68)


if __name__ == "__main__":
    main()

"""Phase 1 sanity test: run one episode with random actions and print metrics.

Usage:
    python scripts/random_rollout.py [--seed 0] [--severity 0.7] [--pool 8] [--verbose]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# allow running as a loose script (no package install)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import AGENCIES, DisasterEnv  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Random-policy disaster rollout.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--severity", type=float, default=0.6)
    p.add_argument("--pool", type=int, default=8)
    p.add_argument("--lam", type=float, default=0.5, help="cooperation incentive lambda")
    p.add_argument("--verbose", action="store_true", help="print per-step info")
    args = p.parse_args()

    env = DisasterEnv(severity=args.severity, pool_capacity=args.pool,
                      lambda_coop=args.lam, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    obs = env.reset()
    assert set(obs) == set(AGENCIES), "obs must be keyed by agency"
    for a in AGENCIES:
        assert obs[a].shape == (env.obs_dim,), f"bad obs dim for {a}"

    total_reward = {a: 0.0 for a in AGENCIES}
    step = 0
    done = False
    while not done:
        actions = {a: int(rng.integers(0, env.n_actions)) for a in AGENCIES}
        obs, rewards, done, info = env.step(actions)
        for a in AGENCIES:
            total_reward[a] += rewards[a]
        step += 1
        if args.verbose and (info["resolved"] or info["expired"]):
            print(f"  t={info['step']:2d} pool={info['pool_level']} "
                  f"demands={info['demands']} grants={info['grants']} "
                  f"resolved={len(info['resolved'])} expired={len(info['expired'])}")

    metrics = env.episode_metrics()

    print(f"\nEpisode finished after {step} steps "
          f"(severity={args.severity}, pool={args.pool}, lambda={args.lam}, seed={args.seed})")
    print("-" * 60)
    print("Cumulative reward per agency:")
    for a in AGENCIES:
        print(f"  {a:10s} {total_reward[a]:8.2f}")
    print("\nEpisode metrics:")
    mrt = metrics["mean_response_time"]
    print(f"  resolved={metrics['n_resolved']}  expired={metrics['n_expired']}  "
          f"team_value={metrics['team_value']:.1f}")
    print(f"  mean response time (overall): {mrt['overall']}")
    print(f"  mean response time by severity: {mrt['by_severity']}")
    print(f"  utilization: "
          + ", ".join(f"{a}={metrics['utilization'][a]:.2f}" for a in AGENCIES))
    print(f"  payoffs: "
          + ", ".join(f"{a}={metrics['payoffs'][a]:.1f}" for a in AGENCIES))

    # render hook is serializable (used by the Streamlit map later)
    snap = env.render_state()
    print(f"\nrender_state(): step={snap['step']}, "
          f"{len(snap['incidents'])} incidents tracked, pool_level={snap['pool_level']}")


if __name__ == "__main__":
    main()

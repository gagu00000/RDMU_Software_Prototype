"""Train MARL regimes and save them for the Streamlit app — IMPLEMENTATION.md §5.

    python train.py --mode independent --lambda 0.0 --episodes 3000 --out models/competitive.pt

Trains with domain randomization, logs the reward curve to
`models/<name>_curve.csv` (+ a PNG if matplotlib is available), saves the
per-agency weights, and reports trained-vs-random team value (P2 acceptance).
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from agents import TrainConfig, Trainer
from agents.trainer import _jains_index
from env import AGENCIES, DisasterEnv


def random_baseline(severity: float, pool: int, lambda_coop: float,
                    n_episodes: int = 30, seed: int = 10_000) -> dict:
    """Random-policy team value on the same fixed eval scenarios (for contrast)."""
    env = DisasterEnv(lambda_coop=lambda_coop, seed=seed)
    rng = np.random.default_rng(seed)
    tvs, jains = [], []
    for _ in range(n_episodes):
        obs = env.reset(severity=severity, pool_capacity=pool,
                        lambda_coop=lambda_coop, seed=int(rng.integers(0, 2**31 - 1)))
        done = False
        while not done:
            actions = {a: int(rng.integers(0, env.n_actions)) for a in AGENCIES}
            obs, _, done, _ = env.step(actions)
        m = env.episode_metrics()
        tvs.append(m["team_value"])
        jains.append(_jains_index(m["payoffs"]))
    return {"team_value_mean": float(np.mean(tvs)),
            "jain_mean": float(np.mean(jains))}


def write_curve_csv(history, path: str) -> None:
    cols = ["episode", "team_value", "team_reward", "jain",
            "n_resolved", "n_expired", "epsilon", "loss"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(history.episode)):
            w.writerow([history.episode[i], history.team_value[i],
                        history.team_reward[i], history.jain[i],
                        history.n_resolved[i], history.n_expired[i],
                        history.epsilon[i], history.loss[i]])


def save_curve_png(history, path: str, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    def smooth(y, w=50):
        y = np.asarray(y, dtype=float)
        if len(y) < w:
            return y
        k = np.ones(w) / w
        return np.convolve(y, k, mode="valid")

    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
    ax[0].plot(history.team_value, alpha=0.25, color="tab:blue")
    sm = smooth(history.team_value)
    ax[0].plot(range(len(history.team_value) - len(sm), len(history.team_value)),
               sm, color="tab:blue", label="team value (smoothed)")
    ax[0].set_ylabel("team value"); ax[0].set_title(title); ax[0].legend()
    ax[1].plot(history.epsilon, color="tab:orange")
    ax[1].set_ylabel("epsilon"); ax[1].set_xlabel("episode")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def ascii_curve(values, bins: int = 20, width: int = 50) -> str:
    """Tiny terminal reward curve when matplotlib is unavailable."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return "(no data)"
    chunks = np.array_split(v, min(bins, len(v)))
    means = [float(np.mean(c)) for c in chunks]
    lo, hi = min(means), max(means)
    span = (hi - lo) or 1.0
    lines = []
    for i, m in enumerate(means):
        n = int((m - lo) / span * width)
        lines.append(f"  {i * len(v) // len(means):4d} | {'#' * n} {m:.1f}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Train a disaster-MARL regime.")
    p.add_argument("--mode", choices=["independent", "vdn", "qmix"],
                   default="independent")
    p.add_argument("--lambda", dest="lambda_coop", type=float, default=0.0)
    p.add_argument("--lambda-conditioned", dest="lambda_conditioned",
                   action="store_true",
                   help="randomize lambda per episode and feed it into the obs "
                        "(one policy for the whole cooperation slider)")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--out", type=str, default="models/competitive.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-severity", type=float, default=0.6)
    p.add_argument("--eval-pool", type=int, default=8)
    p.add_argument("--eval-episodes", type=int, default=30)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    name = os.path.splitext(os.path.basename(args.out))[0]
    curve_csv = os.path.join(os.path.dirname(args.out) or ".", f"{name}_curve.csv")
    curve_png = os.path.join(os.path.dirname(args.out) or ".", f"{name}_curve.png")

    cfg = TrainConfig(mode=args.mode, lambda_coop=args.lambda_coop,
                      lambda_conditioned=args.lambda_conditioned,
                      episodes=args.episodes, seed=args.seed)
    print(f"Training mode={cfg.mode} lambda={cfg.lambda_coop} "
          f"lambda_conditioned={cfg.lambda_conditioned} "
          f"episodes={cfg.episodes} -> {args.out}")
    trainer = Trainer(cfg)
    history = trainer.train()

    trainer.save(args.out)
    write_curve_csv(history, curve_csv)
    has_png = save_curve_png(history, curve_png, f"{name}: team value")

    # P2 acceptance: trained agents should beat random on team value. Evaluate on
    # an easy and a scarce/severe scenario — the learned policy's edge over random
    # is clearest under scarcity (prioritizing high severity for the contested pool).
    scenarios = [("easy", args.eval_severity, args.eval_pool),
                 ("scarce", 1.0, 4)]

    print("\n" + "=" * 60)
    print(f"Saved model      : {args.out}")
    print(f"Reward curve CSV : {curve_csv}")
    print(f"Reward curve PNG : {curve_png if has_png else '(matplotlib unavailable)'}")
    print("-" * 60)
    trained_sum = random_sum = 0.0
    for label, sev, pool in scenarios:
        trained = trainer.evaluate(n_episodes=args.eval_episodes, severity=sev, pool=pool)
        rnd = random_baseline(sev, pool, args.lambda_coop, n_episodes=args.eval_episodes)
        trained_sum += trained["team_value_mean"]
        random_sum += rnd["team_value_mean"]
        print(f"[{label}] severity={sev} pool={pool} "
              f"({args.eval_episodes} eps, greedy)")
        print(f"    trained team value : {trained['team_value_mean']:6.1f} "
              f"+/- {trained['team_value_std']:5.1f}   (jain {trained['jain_mean']:.3f}, "
              f"resolved {trained['n_resolved_mean']:.1f})")
        print(f"    random  team value : {rnd['team_value_mean']:6.1f}"
              f"                 (jain {rnd['jain_mean']:.3f})")
    lift = trained_sum - random_sum
    print("-" * 60)
    print(f"  total lift over random : {lift:+.1f} "
          f"({'PASS' if lift > 0 else 'FAIL'} P2 beats-random)")
    print("-" * 60)
    print("Reward curve (team value, binned):")
    print(ascii_curve(history.team_value))


if __name__ == "__main__":
    main()

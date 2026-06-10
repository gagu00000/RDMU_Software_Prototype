"""Phase 3 deliverable: compare regimes on MATCHED scenarios/seeds.

Rolls each saved regime (competitive / coop_mid / coop_full, plus a random
baseline) over the same (severity, pool, seed) episodes and reports team value
and Jain's fairness index. P3 acceptance: a cooperative regime should achieve
both higher team value AND higher Jain's index than competitive.

    python scripts/compare_regimes.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import load_policy            # noqa: E402
from agents.trainer import _jains_index   # noqa: E402
from env import AGENCIES, DisasterEnv     # noqa: E402

MODELS = {
    "competitive": "models/competitive.pt",
    "coop_mid": "models/coop_mid.pt",
    "coop_full": "models/coop_full.pt",
    "qmix": "models/qmix.pt",          # Phase 6 stretch (advanced cooperative)
}
# matched evaluation scenarios (the slider corners the app will exercise)
SCENARIOS = [("mid", 0.6, 8), ("scarce", 1.0, 4), ("severe", 1.0, 8)]
N_SEEDS = 40
BASE_SEED = 777


def matched_seeds(n: int, base: int) -> list[int]:
    rng = np.random.default_rng(base)
    return [int(rng.integers(0, 2**31 - 1)) for _ in range(n)]


def rollout(agents, severity: float, pool: int, seeds: list[int],
            random_policy: bool = False) -> dict:
    env = DisasterEnv(seed=BASE_SEED)
    rng = np.random.default_rng(BASE_SEED)
    tv, jain, res, exp, rt = [], [], [], [], []
    for s in seeds:
        obs = env.reset(severity=severity, pool_capacity=pool, lambda_coop=0.0, seed=s)
        done = False
        while not done:
            if random_policy:
                actions = {a: int(rng.integers(0, env.n_actions)) for a in AGENCIES}
            else:
                actions = {a: agents[a].act(obs[a], greedy=True) for a in AGENCIES}
            obs, _, done, _ = env.step(actions)
        m = env.episode_metrics()
        tv.append(m["team_value"])
        jain.append(_jains_index(m["payoffs"]))
        res.append(m["n_resolved"])
        exp.append(m["n_expired"])
        if m["mean_response_time"]["overall"] is not None:
            rt.append(m["mean_response_time"]["overall"])
    return {
        "team_value": float(np.mean(tv)),
        "jain": float(np.mean(jain)),
        "resolved": float(np.mean(res)),
        "expired": float(np.mean(exp)),
        "resp_time": float(np.mean(rt)) if rt else float("nan"),
    }


def main() -> None:
    seeds = matched_seeds(N_SEEDS, BASE_SEED)
    loaded = {}
    for name, path in MODELS.items():
        if os.path.exists(path):
            loaded[name], _ = load_policy(path)
        else:
            print(f"(skip {name}: {path} not found)")

    print(f"\nMatched comparison over {N_SEEDS} seeds per scenario "
          f"(greedy inference)\n" + "=" * 72)
    overall = {name: {"tv": [], "jn": []} for name in list(loaded) + ["random"]}
    for label, sev, pool in SCENARIOS:
        print(f"\n[{label}]  severity={sev}  pool={pool}")
        print(f"  {'regime':12s} {'team_val':>9s} {'jain':>6s} "
              f"{'resolved':>9s} {'expired':>8s} {'resp_t':>7s}")
        rows = {name: rollout(ag, sev, pool, seeds) for name, ag in loaded.items()}
        rows["random"] = rollout(None, sev, pool, seeds, random_policy=True)
        for name, r in rows.items():
            print(f"  {name:12s} {r['team_value']:9.1f} {r['jain']:6.3f} "
                  f"{r['resolved']:9.1f} {r['expired']:8.1f} {r['resp_time']:7.2f}")
            if name in overall:
                overall[name]["tv"].append(r["team_value"])
                overall[name]["jn"].append(r["jain"])

    # P3 verdict: best cooperative regime vs competitive, averaged over scenarios
    print("\n" + "=" * 72)
    if "competitive" in overall and any(k.startswith("coop") for k in loaded):
        comp_tv = np.mean(overall["competitive"]["tv"])
        comp_jn = np.mean(overall["competitive"]["jn"])
        print(f"competitive : team_value={comp_tv:.1f}  jain={comp_jn:.3f}")
        for name in [k for k in loaded if k.startswith("coop")]:
            tv = np.mean(overall[name]["tv"])
            jn = np.mean(overall[name]["jn"])
            tv_ok = tv > comp_tv
            jn_ok = jn > comp_jn
            verdict = "PASS" if (tv_ok and jn_ok) else "partial" if (tv_ok or jn_ok) else "FAIL"
            print(f"{name:12s}: team_value={tv:.1f} ({'+' if tv_ok else '-'})  "
                  f"jain={jn:.3f} ({'+' if jn_ok else '-'})   "
                  f"P3 [{verdict}] (coop > competitive on both)")
    else:
        print("Need competitive + at least one coop_* model for the P3 verdict.")


if __name__ == "__main__":
    main()

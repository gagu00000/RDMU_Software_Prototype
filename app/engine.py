"""Inference/replay engine for the Streamlit app (PLAN section 8: NO training
in the app — load saved nets, run fast rollouts, compute GT + metrics).

Kept separate from the UI so it is import-safe and unit-testable. The app wraps
these in st.cache_resource / st.cache_data.
"""

from __future__ import annotations

import os

import numpy as np

from agents import load_policy
from env import AGENCIES, DisasterEnv
from game_theory import (bargaining_allocator, episode_snapshot, jains_index,
                         mean_response_time, shapley_values, utilization)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "models")

# regime -> (label, model file, cooperative-allocator?, lambda-conditioned?)
# Phase 6 adds qmix (advanced cooperative) and adaptive (one lambda-conditioned
# policy spanning the whole slider; its allocator follows the slider lambda).
REGIMES = {
    "competitive": ("Competitive (independent DQN, greedy pool)", "competitive.pt", False, False),
    "coop_mid": ("Cooperative (VDN λ=0.5, bargaining pool)", "coop_mid.pt", True, False),
    "coop_full": ("Cooperative (VDN λ=1.0, bargaining pool)", "coop_full.pt", True, False),
    "qmix": ("QMIX (advanced cooperative, bargaining pool)", "qmix.pt", True, False),
    "adaptive": ("Adaptive (λ-conditioned, continuous slider)", "adaptive.pt", None, True),
}


def regime_for_lambda(lam: float) -> str:
    """Snap the continuous cooperation slider to the nearest trained regime."""
    if lam < 0.25:
        return "competitive"
    if lam < 0.75:
        return "coop_mid"
    return "coop_full"


def model_path(regime: str) -> str:
    return os.path.join(MODELS_DIR, REGIMES[regime][1])


def available_regimes() -> list[str]:
    return [r for r in REGIMES if os.path.exists(model_path(r))]


def _is_cooperative(regime: str, lam: float) -> bool:
    """Whether to install the bargaining pool allocator. For the adaptive
    policy this follows the slider lambda (cooperative once λ ≥ 0.25)."""
    coop = REGIMES[regime][2]
    return (lam >= 0.25) if coop is None else bool(coop)


def _augment(obs: dict, lam: float, conditioned: bool) -> dict:
    if not conditioned:
        return obs
    return {a: np.concatenate([obs[a], np.array([lam], dtype=np.float32)])
            for a in AGENCIES}


def run_episode(regime: str, severity: float, pool: int, seed: int,
                lam: float = 1.0, policies: dict | None = None) -> dict:
    """Roll out one greedy episode for `regime` and record everything the
    dashboard needs: per-step grid snapshots, allocation rows, a cooperation
    index, final metrics, payoffs and the resolved-incident log. `lam` is the
    cooperation slider value (used for the adaptive policy's input + allocator)."""
    agents = policies[regime] if policies else load_policy(model_path(regime))[0]
    conditioned = REGIMES[regime][3]
    cooperative = _is_cooperative(regime, lam)

    env = DisasterEnv(seed=seed)
    if cooperative:
        env.set_pool_allocator(bargaining_allocator)
    obs = _augment(env.reset(severity=severity, pool_capacity=pool, seed=seed),
                   lam, conditioned)

    snapshots = [env.render_state()]
    alloc_rows: list[dict] = []
    coop_timeline: list[dict] = []
    cum_handoff = cum_final = 0
    cum_units = {a: 0 for a in AGENCIES}
    team_curve = [0.0]
    cum_team = 0.0

    done = False
    while not done:
        actions = {a: agents[a].act(obs[a], greedy=True) for a in AGENCIES}
        obs, _, done, info = env.step(actions)
        obs = _augment(obs, lam, conditioned)
        snapshots.append(env.render_state())
        cum_handoff += info["handoffs"]
        cum_final += info["finals"]
        denom = cum_handoff + cum_final
        coop_timeline.append({
            "step": info["step"],
            "coop_index": (cum_handoff / denom) if denom else 0.0,
            "resolved_cum": cum_final,
        })
        cum_team += info["team_value"]
        team_curve.append(cum_team)
        for a in AGENCIES:
            cum_units[a] += info["grants"][a]
            if info["grants"][a] > 0 or info["demands"][a] > 0:
                alloc_rows.append({
                    "step": info["step"], "agency": a,
                    "demanded": info["demands"][a], "granted": info["grants"][a]})

    metrics = env.episode_metrics()
    payoffs = metrics["payoffs"]
    shapley = shapley_values(episode_snapshot(metrics["resolved_log"]))
    return {
        "regime": regime,
        "label": REGIMES[regime][0],
        "cooperative": cooperative,
        "snapshots": snapshots,
        "alloc_rows": alloc_rows,
        "coop_timeline": coop_timeline,
        "team_curve": team_curve,
        "cum_units": cum_units,
        "payoffs": payoffs,
        "shapley": shapley,
        "metrics": {
            "team_value": metrics["team_value"],
            "n_resolved": metrics["n_resolved"],
            "n_expired": metrics["n_expired"],
            "jain": jains_index(payoffs),
            "response_time": mean_response_time(metrics["resolutions"]),
            "utilization": metrics["utilization"],
        },
    }


def sensitivity_grid(regime: str, severities, pools, seeds=(0, 1, 2),
                     lam: float = 1.0, policies: dict | None = None) -> dict:
    """Coarse (severity x pool) sweep of team value and fairness for Output B's
    heatmap. Averaged over a few seeds; cached by the app."""
    agents = policies[regime] if policies else load_policy(model_path(regime))[0]
    conditioned = REGIMES[regime][3]
    cooperative = _is_cooperative(regime, lam)
    tv = np.zeros((len(severities), len(pools)))
    jn = np.zeros((len(severities), len(pools)))
    for i, sev in enumerate(severities):
        for j, pool in enumerate(pools):
            tvs, jns = [], []
            for s in seeds:
                env = DisasterEnv(seed=int(s))
                if cooperative:
                    env.set_pool_allocator(bargaining_allocator)
                obs = _augment(env.reset(severity=float(sev), pool_capacity=int(pool),
                                         seed=int(s)), lam, conditioned)
                done = False
                while not done:
                    acts = {a: agents[a].act(obs[a], greedy=True) for a in AGENCIES}
                    obs, _, done, _ = env.step(acts)
                    obs = _augment(obs, lam, conditioned)
                m = env.episode_metrics()
                tvs.append(m["team_value"])
                jns.append(jains_index(m["payoffs"]))
            tv[i, j] = float(np.mean(tvs))
            jn[i, j] = float(np.mean(jns))
    return {"severities": list(severities), "pools": list(pools),
            "team_value": tv, "jain": jn}

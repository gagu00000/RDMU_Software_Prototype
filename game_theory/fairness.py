"""Fairness & performance metrics — IMPLEMENTATION.md section 3.3.

These are the Output-D numbers (PLAN section 7): Jain's fairness index over
per-agency payoffs, mean response time (overall + per severity), and per-agency
resource utilization. Pure functions over plain data so the Streamlit app and
the training/eval scripts share one implementation.
"""

from __future__ import annotations

import numpy as np

AGENCIES = ("medical", "rescue", "logistics")


def jains_index(payoffs) -> float:
    """Jain's fairness index J = (sum x_i)^2 / (n * sum x_i^2), in [1/n, 1].

    1.0 = perfectly equal payoffs; 1/n = all value to a single agency. Accepts a
    dict of per-agency payoffs or a sequence."""
    x = np.asarray(list(payoffs.values()) if isinstance(payoffs, dict) else payoffs,
                   dtype=np.float64)
    n = len(x)
    denom = n * np.sum(x ** 2)
    if denom <= 0:
        return 1.0  # all-zero payoffs -> treat as perfectly equal by convention
    return float((x.sum() ** 2) / denom)


def mean_response_time(resolutions) -> dict:
    """Mean steps from incident spawn to resolution, overall and per severity.

    `resolutions` is a list of (response_time, severity) tuples (as produced by
    DisasterEnv.episode_metrics()['resolutions'])."""
    rts = [rt for rt, _ in resolutions]
    per_sev: dict[int, list[int]] = {1: [], 2: [], 3: []}
    for rt, sev in resolutions:
        per_sev.setdefault(int(sev), []).append(rt)
    return {
        "overall": float(np.mean(rts)) if rts else None,
        "by_severity": {s: (float(np.mean(v)) if v else None)
                        for s, v in sorted(per_sev.items())},
    }


def utilization(usage_log: dict[str, list[float]]) -> dict[str, float]:
    """Per-agency mean utilization (committed/capacity averaged over steps)."""
    return {a: (float(np.mean(v)) if v else 0.0) for a, v in usage_log.items()}

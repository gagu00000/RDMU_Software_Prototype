# Disaster Response Coordination Simulator — Build Spec (PLAN.md)

Single source of truth for this project. Claude Code should read this file before
implementing any phase. Keep prompts short, e.g. "Implement Phase 1 per PLAN.md".

Course: Reasoning and Decision Making Under Uncertainty (MAIB).
Exam topic: Topic 4 — disaster response coordination simulator using Multi-Agent
Systems and Game Theory. Deliverable: a hosted Streamlit web app ("software").

---

## 1. What we are building (one paragraph)

A disaster strikes a city grid. Three independent agencies — **medical, rescue,
logistics** — each run their own deep-RL policy and must coordinate to resolve
incidents under scarcity. A **game-theoretic allocation layer** divides a shared,
contested resource pool among the agencies each step (greedy/self-interested in the
competitive regime; Nash bargaining / Shapley split in the cooperative regime). A
Streamlit dashboard lets the user move three sliders (disaster severity, resource
availability, cooperation incentive) and watch coordination outcomes, strategy
evolution, payoff distribution, and performance metrics.

This is a genuine multi-agent system: 3 separate policy networks, 3 separate
observations, 3 separate action choices, trained with CTDE (centralized training,
decentralized execution). It is NOT a single controller emitting joint actions.

---

## 2. Course concepts covered (need >=4, we have ~6)

- Decision making / designing decision agents (wk1)
- MDP + sequential decision making (wk4/5)
- Deep Q-learning / estimation methods (wk7)
- Multi-agent reasoning: Nash, best response (wk9)
- Multi-agent sequential decisions: Markov games, Nash Q-learning (wk10)
- Utility theory / games / Shapley value (wk3)
- (Bonus) Multicriteria decision making — fairness vs efficiency trade-off (wk11)

---

## 3. Topic-4 requirement -> design mapping (must all stay satisfied)

| Topic 4 requirement | How we satisfy it |
|---|---|
| MAS + Game Theory | Deep MARL (MAS) + Nash bargaining & Shapley (game theory), both load-bearing |
| 3 agencies coordinate in a disaster | Medical / rescue / logistics, distinct roles, on a grid |
| Cooperative AND competitive dynamics | Two regimes over a CONTESTED shared resource pool; competition is visible (grabbing, congestion, unserved incidents) |
| Use game theory to allocate resources fairly | Shared pool split each step by Nash bargaining / Shapley — inside the loop, not post-hoc |
| User modifies severity / resources / cooperation | Three sliders, each wired to real mechanics |
| Visualize strategy evolution under stress & scarcity | Cooperation-index timeline + sensitivity view across severity/scarcity |
| Output A: coordination dashboard | Grid map + per-step allocation table |
| Output B: strategy evolution, coop vs comp | Timeline + regime comparison + stress/scarcity sensitivity |
| Output C: payoff distribution (Shapley/bargaining) | Shapley bar chart + Nash bargaining split comparison |
| Output D: response time, utilization, fairness index | Mean response time, per-agency utilization, Jain's index |

---

## 4. Environment spec (env/disaster_env.py)

Gym-style multi-agent (Markov game) environment.

- **Grid:** N x N (default 10x10).
- **Incidents:** spawn over time with a severity level (1-3). Spawn rate and
  intensity scale with the `disaster_severity` parameter. Some incidents require a
  SEQUENCE across agencies (e.g. logistics clears route -> rescue extracts victim ->
  medical treats), creating interdependence so cooperation matters.
- **Agencies (3 agents), distinct roles:**
  - Medical: treats/evacuates casualties; uses ambulances + hospital bed capacity.
  - Rescue: extracts trapped victims; uses rescue teams/equipment.
  - Logistics: clears routes / delivers supplies; enables the other two.
- **Shared contested resource pool:** a central pool of scarce assets (e.g. heavy
  transport units + supply units) that all three draw from. Total capacity set by
  `resource_availability`. This pool is what makes competition real.
- **Per-agent observation (local):** nearby incidents (positions/severity), own
  resource levels, current shared-pool level, own position(s).
- **Per-agent action (discrete):** move toward / act on a target incident cell;
  request K units from the shared pool. Keep the action space small.
- **Reward:** `r_i = (1 - lambda) * individual_i + lambda * team`, where
  `individual_i` = value of incidents this agency resolved, `team` = total team
  value resolved. `lambda` = cooperation incentive (0 = selfish, 1 = fully
  cooperative).
- **step() / reset() / render hook** for the Streamlit map.
- Must support **domain randomization** at training: randomize severity / pool size
  within ranges so policies generalize to slider changes (avoid overfitting one setup).

---

## 5. MARL layer (agents/)

- `dqn.py`: small MLP Q-network + experience replay + target network + epsilon decay.
  Keep the net small so it loads fast on Streamlit Cloud (inference only there).
- `trainer.py`: CTDE training loop with two modes:
  - **Independent (competitive):** each agency optimizes its own reward; shared pool
    allocated greedily / first-come (self-interested grab).
  - **VDN (cooperative):** additive value decomposition Q_tot = sum_i Q_i, shared
    team reward; shared pool allocated by the game-theory layer (bargaining/Shapley).
- Train at a few lambda levels (e.g. 0.0, 0.5, 1.0). Slider selects nearest regime.
- **Stretch:** QMIX (monotonic mixing net) as an "advanced cooperative" mode for
  innovation marks; lambda-conditioned policy for a continuous slider.

---

## 6. Game-theory allocation + fairness layer (game_theory/)

This is the layer that allocates the shared pool AND reports fairness.

- `bargaining.py` — **Nash bargaining solution.** Each step, agencies have demands
  and a disagreement outcome (what they get with no shared resources). Split the pool
  by maximizing the product of (utility_i - disagreement_i). For 3 agents this is a
  tiny convex problem (closed-form or scipy.optimize). Yields a Pareto-fair,
  proportional-fair split.
- `shapley.py` — **Shapley value over the 3 agencies.** Coalition value v(S) = team
  outcome achievable by subset S. With 3 players there are only 8 coalitions, so
  compute EXACTLY (no Monte Carlo needed; mention MC as the scalable method in the
  PPT). Used (a) as an alternative fair split of the pool, and (b) for the payoff
  distribution chart.
- `fairness.py`:
  - Jain's index over per-agency payoffs: J = (sum x_i)^2 / (n * sum x_i^2), in [1/n, 1].
  - Mean response time = steps from incident spawn to resolution (also by severity).
  - Resource utilization = fraction of each agency's capacity in use, averaged.

**Competitive vs cooperative contrast (the key story):**
- Competitive regime -> greedy grab -> low Jain's index, more unserved high-severity
  incidents, longer response times.
- Cooperative regime -> bargaining/Shapley split -> high Jain's index, Pareto-better
  team outcome. This single mechanism drives Output B and Output C.

---

## 7. Streamlit app (app/streamlit_app.py)

Loads saved nets + cached results; runs inference/replay only (NO training in app).

- **Sidebar sliders:** disaster severity, resource availability, cooperation
  incentive (lambda). A "Run scenario" button.
- **Output A — Coordination dashboard:** grid map (agencies, incidents colored by
  severity, who is assigned where) with a step slider/animation + allocation table.
- **Output B — Strategy evolution:** cooperation-index timeline over the episode +
  a sensitivity panel (how cooperation/competition and outcomes shift as severity
  rises / resources shrink).
- **Output C — Payoff distribution:** Shapley-value bar chart per agency + Nash
  bargaining split for comparison.
- **Output D — Metrics panel:** mean response time, per-agency utilization, Jain's
  fairness index; competitive vs cooperative side by side.

---

## 8. Reliability principle (protects the Demonstration marks)

Train everything offline -> save per-agency networks + a results cache to `models/`.
The Streamlit app only runs fast local inference + computes bargaining/Shapley/
metrics. Nothing trains live, so the demo is fast and cannot crash mid-presentation.
Keep the world small (10x10, 3 agents, few incidents) so training is minutes.

---

## 9. Repo structure

```
disaster-marl/
├── PLAN.md                     # this file
├── requirements.txt            # torch, gymnasium, numpy, scipy, streamlit, plotly
├── env/
│   └── disaster_env.py
├── agents/
│   ├── dqn.py
│   └── trainer.py
├── game_theory/
│   ├── bargaining.py
│   ├── shapley.py
│   └── fairness.py
├── train.py                    # trains lambda regimes, saves to models/
├── models/                     # saved nets + cached episode results
└── app/
    └── streamlit_app.py
```

---

## 10. Build order (each phase ends with something runnable)

- **Phase 1 — Environment.** `disaster_env.py`: grid, incident spawning, 3 agency
  roles, shared pool, step/reset/render, reward with lambda. Sanity-test with random
  agents; confirm metrics compute. Runnable: random-policy simulation.
- **Phase 2 — DQN + competitive training.** `agents/dqn.py`, `agents/trainer.py`
  (independent mode), `train.py`. Save competitive model. Runnable: trained
  competitive agents + reward curve.
- **Phase 3 — Cooperative regime (VDN).** Add VDN mode; train lambda levels.
  Runnable: cooperative agents; can compare to competitive.
- **Phase 4 — Game-theory layer.** `bargaining.py`, `shapley.py`, `fairness.py`;
  wire bargaining/Shapley into the shared-pool allocation; compute payoff + metrics.
  Runnable: full backend with fairness numbers.
- **Phase 5 — Streamlit app.** Load models, run inference, render Outputs A-D with
  the 3 sliders. Runnable: the deliverable. Deploy to Streamlit Community Cloud.
- **Phase 6 — Stretch.** QMIX mode; lambda-conditioned policy; polished visuals.

---

## 11. Deployment notes

- Host on Streamlit Community Cloud from a GitHub repo.
- Keep networks small so torch loads fast; inference only on the host.
- If a Google Colab submission link is later required, mirror the code in a commented
  notebook that can also launch the app via a tunnel (pyngrok/localtunnel).

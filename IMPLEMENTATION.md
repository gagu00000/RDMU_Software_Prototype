# Implementation Plan — Disaster Response MARL Simulator (IMPLEMENTATION.md)

Companion to PLAN.md. PLAN.md = what & why; this file = exactly how. Claude Code
should follow this for technical detail. Build in the phase order in section 9.

---

## 0. Tech stack & requirements.txt

```
torch>=2.2
gymnasium>=0.29
numpy>=1.26
scipy>=1.11          # Nash bargaining optimization
streamlit>=1.36
plotly>=5.22         # grid map + charts
pandas>=2.2
```

Design rule: small networks, train offline, app does inference only. CPU is fine for
a 10x10 / 3-agent env; no GPU dependency required.

---

## 1. Environment — env/disaster_env.py

A Markov game with 3 agents. Use a **task-selection abstraction** (agents pick which
incident to commit to, travel time derived from distance) rather than per-cell
movement. This keeps the action space tiny and makes Phase 3 converge — the single
biggest risk. The map is still fully visualizable.

### 1.1 Incidents and interdependence (the coordination driver)

Each incident has: `id, (x, y), severity in {1,2,3}, type, current_stage, spawn_step,
deadline`. Types encode a required agency sequence (state machine):

- `TRAPPED`  : logistics (clear route) -> rescue (extract) -> medical (treat)
- `INJURED`  : medical only
- `BLOCKED`  : logistics only
- `STRANDED` : logistics -> medical

An agency may only act on an incident if (a) it owns the current stage and (b) the
prior stage is complete. Completing the final stage resolves the incident and yields
`value = severity * BASE_VALUE`. If `step > deadline` before resolution, the incident
EXPIRES -> large negative team signal (this is the "stress / scarcity" pressure).

### 1.2 Shared contested resource pool

Central pool of `C` units (set by `resource_availability`). Acting on certain stages
requires `req` units from the pool (e.g., logistics route-clearing needs transport
units; medical treat needs an ambulance unit). Each step, chosen tasks generate
demands; if total demand > C, the game-theory layer (section 3) allocates. An agency
denied units cannot complete its action this step (-> delay -> longer response time).
This is what makes competition real and visible.

### 1.3 Per-agent observation (local, fixed length)

Let `K = 5` candidate incidents (nearest incidents this agency can legally act on).
Observation vector per agent:

```
[ own_free_capacity_norm,
  own_committed_norm,
  shared_pool_level_norm,
  for each of K candidates:
      [ dist_norm, severity_norm, stage_onehot(4),
        waiting_time_norm, teammate_already_assigned(0/1) ] ]
```

Dim ≈ 3 + K*8 = 43. Pad with zeros when fewer than K candidates exist.
(`teammate_already_assigned` is locally observable and lets cooperative agents avoid
duplication.)

### 1.4 Per-agent action

`Discrete(K + 1)`: 0..K-1 = commit to candidate j; K = HOLD (idle). Resource requests
are implied by the chosen task and arbitrated by the pool layer — keeps a single
clean discrete head.

### 1.5 Reward

```
r_i = (1 - lambda) * value_resolved_by_i
    + lambda      * team_value_resolved
    - STEP_PENALTY
    - EXPIRE_PENALTY * expired_high_severity   # team-shared
```
`lambda` = cooperation incentive in [0,1]. STEP_PENALTY (small) rewards speed.

### 1.6 Episode & domain randomization

- `T = 60` steps. Incidents spawn per a Poisson-ish rate scaled by `disaster_severity`.
- Episode ends at T or when all incidents resolved/expired.
- TRAINING: each episode sample `severity_rate ∈ [0.2, 1.0]` and `C ∈ [C_min, C_max]`
  so policies generalize across slider settings (no overfitting to one config).

### 1.7 Public API

```python
class DisasterEnv:
    def __init__(self, grid=10, n_candidates=5, horizon=60,
                 lambda_coop=0.0, severity=0.5, pool_capacity=8, seed=None): ...
    def reset(self) -> dict[str, np.ndarray]:        # {"medical":obs, "rescue":obs, "logistics":obs}
    def step(self, actions: dict[str,int]) -> tuple[dict, dict, bool, dict]:
        # returns (obs, rewards, done, info); info carries demands, resolutions, etc.
    def pending_demands(self) -> dict[str,int]:      # pool demand this step, for the GT layer
    def render_state(self) -> dict:                  # serializable snapshot for the map
    def episode_metrics(self) -> dict:               # response time, utilization, payoffs
```

---

## 2. MARL layer — agents/

### 2.1 dqn.py

```python
class QNet(nn.Module):           # MLP: in -> 128 -> 128 -> n_actions, ReLU
class ReplayBuffer:              # capacity 50_000; sample(batch)
class DQNAgent:
    # holds QNet online+target, optimizer, epsilon
    def act(self, obs, greedy=False) -> int
    def push(self, transition); def learn(self) -> float
    def sync_target(self)
```

### 2.2 trainer.py — two CTDE modes

- **Independent (competitive):** each agent has its own DQNAgent, learns on its own
  `r_i` (lambda=0). Pool allocated GREEDILY (priority = severity, ties broken by
  arrival). Standard per-agent TD loss.
- **VDN (cooperative):** `Q_tot = sum_i Q_i(o_i, a_i)`. TD target uses TEAM reward:
  `y = r_team + gamma * max_{a'} Q_tot(o', a')`, loss `(y - Q_tot)^2`, backprop through
  all three nets jointly. Decentralized execution: each agent picks `argmax_a Q_i`.
  Pool allocated by the game-theory layer (section 3).

Train and save these regimes (slider snaps to nearest):
- `models/competitive.pt`  (Independent, lambda=0, greedy pool)
- `models/coop_mid.pt`      (VDN, lambda=0.5, bargaining pool)
- `models/coop_full.pt`     (VDN, lambda=1.0, bargaining pool)

**Stretch:** QMIX (monotonic mixing net via hypernetworks) as an advanced cooperative
mode; lambda-conditioned single policy (feed lambda into obs) for a continuous slider.

### 2.3 Hyperparameters

| param | value |
|---|---|
| hidden | [128, 128] |
| gamma | 0.99 |
| lr | 1e-3 (Adam) |
| batch | 64 |
| replay capacity | 50_000 |
| target sync | every 200 learn steps (or soft tau=0.01) |
| epsilon | 1.0 -> 0.05 linear over first 50% of episodes |
| episodes | 3000 (raise if not converged) |
| BASE_VALUE | 10 ; STEP_PENALTY 0.05 ; EXPIRE_PENALTY 5 |

---

## 3. Game-theory layer — game_theory/

### 3.1 bargaining.py — Nash Bargaining Solution

Split pool capacity `C` among the 3 agencies given each agency's marginal utility of
units this step and a disagreement point `d_i` (utility with zero shared units).

```python
def nash_bargaining(utilities, disagreement, capacity) -> np.ndarray:
    # maximize  prod_i ( u_i(x_i) - d_i )   s.t.  sum x_i <= C, x_i >= 0, u_i(x_i) >= d_i
    # u_i concave (diminishing returns). Solve via scipy.optimize.minimize on
    # -sum_i log(u_i(x_i) - d_i + eps). Small (3 vars), fast, deterministic.
```
Yields a Pareto-optimal, proportional-fair split.

### 3.2 shapley.py — exact Shapley value (n=3 -> 8 coalitions)

```python
def coalition_value(S, env_snapshot) -> float:
    # team value coalition S can produce if S alone shares the full pool optimally
def shapley_values(env_snapshot) -> dict[str,float]:
    # phi_i = sum_{S subset N\{i}} |S|!(n-|S|-1)!/n! * (v(S+i) - v(S))
    # n=3 -> enumerate all 8 subsets exactly (no Monte Carlo needed)
```
Used two ways: (a) optional fair split of the pool (∝ phi_i); (b) the payoff-
distribution chart = each agency's fair credit of the team outcome. (Mention MC
approximation in the PPT as the method that scales beyond a few agents.)

### 3.3 fairness.py

```python
def jains_index(payoffs) -> float            # (sum x)^2 / (n * sum x^2), in [1/n, 1]
def mean_response_time(resolutions) -> dict   # overall + per severity
def utilization(usage_log) -> dict[str,float] # per-agency committed/capacity, averaged
```

### 3.4 Competitive vs cooperative contrast (the headline result)

- Competitive: greedy pool -> low Jain's index, more expired high-severity incidents,
  longer response time.
- Cooperative: bargaining/Shapley pool + VDN -> high Jain's index, Pareto-better team
  outcome. This drives Output B (regime contrast) and Output C (payoff distribution).

---

## 4. Streamlit app — app/streamlit_app.py

Load saved nets with `st.cache_resource`; cache episode rollouts with `st.cache_data`.
NO training in the app.

- **Sidebar:** sliders `disaster_severity (0.2-1.0)`, `resource_availability (pool C)`,
  `cooperation_incentive (lambda 0-1)`; seed; "Run scenario" button.
- **Output A — Coordination dashboard:** Plotly grid scatter — incidents colored by
  severity, marker by stage; agency markers; assignment lines. A step slider scrubs
  through the episode. Below: per-step allocation table (agency -> incident, pool units
  granted).
- **Output B — Strategy evolution:** line chart of a cooperation index over the
  episode (e.g., fraction of handoffs completed vs solo grabs), PLUS a precomputed
  sensitivity heatmap of team outcome / fairness across (severity x pool capacity).
- **Output C — Payoff distribution:** grouped bar chart, Shapley phi_i vs Nash
  bargaining split per agency.
- **Output D — Metrics:** cards for mean response time, per-agency utilization, Jain's
  index; competitive vs cooperative shown side by side.

---

## 5. train.py

CLI: `python train.py --mode {independent,vdn} --lambda L --episodes N --out PATH`.
Trains with domain randomization, logs reward curve to `models/<name>_curve.csv`,
saves weights + a small results cache used by the app's sensitivity heatmap.

---

## 6. Repo layout

(as in PLAN.md section 9; add `models/*.pt`, `models/*_curve.csv`, `models/cache.json`)

---

## 7. Acceptance criteria per phase

- **P1 Environment:** random-agent rollout runs without error; `episode_metrics()`
  returns sane response time / utilization / payoffs; incidents follow the stage
  machine; expired incidents penalized.
- **P2 Competitive DQN:** reward curve rises and plateaus; trained agents beat random
  on team value; `models/competitive.pt` saved.
- **P3 Cooperative VDN:** cooperative regime achieves higher team value AND higher
  Jain's index than competitive on matched scenarios (the core result).
- **P4 Game theory:** `nash_bargaining` returns a feasible Pareto split; `shapley_values`
  sum to the team value (efficiency check); Jain's index moves as expected between
  regimes.
- **P5 App:** all 3 sliders change outputs; 4 panels render; deploys on Streamlit
  Cloud; inference is instant.

---

## 8. Risks & mitigations

- **VDN won't converge / coop not better than comp (highest risk):** shrink grid to
  8x8, reduce incident types to TRAPPED + INJURED, increase EXPIRE_PENALTY, add reward
  shaping for completed handoffs, train longer. Validate P3 before building the app.
- **Slider changes break a policy trained on one config:** domain randomization in
  training (section 1.6) — non-negotiable.
- **Streamlit Cloud heavy/slow:** keep nets at [128,128]; inference only; cache rollouts.
- **Demo fragility:** never train live; ship saved nets + cached results.

---

## 9. Build order with ready-to-paste Claude Code prompts

Keep PLAN.md + IMPLEMENTATION.md in the repo; each prompt just points at them.

- **Phase 1:** `Read PLAN.md and IMPLEMENTATION.md. Implement Phase 1: env/disaster_env.py per section 1. Add a scripts/random_rollout.py that runs one episode with random actions and prints episode_metrics(). Stop there.`
- **Phase 2:** `Implement Phase 2 per IMPLEMENTATION.md section 2: agents/dqn.py and agents/trainer.py (independent mode) and train.py. Train competitive.pt and show the reward curve. Stop.`
- **Phase 3:** `Implement Phase 3: VDN cooperative mode in trainer.py; train coop_mid.pt and coop_full.pt. Compare team value and Jain's index vs competitive on matched seeds. Stop.`
- **Phase 4:** `Implement Phase 4 per section 3: game_theory/bargaining.py, shapley.py, fairness.py; wire bargaining/Shapley into the pool allocation; run the P4 acceptance checks. Stop.`
- **Phase 5:** `Implement Phase 5: app/streamlit_app.py per section 4 with all four outputs and three sliders, loading saved models and running inference only. Stop.`
- **Phase 6 (optional):** `Add QMIX mode and a lambda-conditioned policy as described in section 2.2.`

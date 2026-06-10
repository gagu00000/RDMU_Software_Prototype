# Disaster Response Coordination Simulator

Multi-Agent Reinforcement Learning + Game Theory for disaster-response
coordination (course: *Reasoning and Decision Making Under Uncertainty*, Topic 4).
Three agencies — **medical / rescue / logistics** — coordinate to resolve
interdependent incidents on a city grid under resource scarcity. A game-theoretic
layer (Nash bargaining / Shapley) allocates a contested shared resource pool and
attributes credit. A Streamlit dashboard exposes three sliders and four outputs.

See [PLAN.md](PLAN.md) (what & why) and [IMPLEMENTATION.md](IMPLEMENTATION.md)
(how) for the full spec.

## Setup

```bash
pip install -r requirements.txt
```

## Run the app (the deliverable)

```bash
streamlit run app/streamlit_app.py
```

Sliders: **disaster severity**, **resource availability** (shared pool C),
**cooperation incentive λ** (snaps to the nearest trained regime). Four tabs:
- **A · Coordination** — grid map (incidents by severity/stage, agency
  assignments) with a step scrubber + per-step pool-allocation table.
- **B · Strategy evolution** — cooperation-index timeline (cooperative vs
  competitive) + a severity × pool sensitivity heatmap.
- **C · Payoff distribution** — exact Shapley credit per agency vs the Nash
  bargaining pool split.
- **D · Metrics** — team value, response time, utilization, Jain's fairness
  index; competitive vs cooperative side by side.

The app is **inference only** — it loads saved nets from `models/` and computes
bargaining/Shapley/metrics live; nothing trains in the app.

## Reproduce the models (offline training)

```bash
python train.py --mode independent --lambda 0.0 --episodes 3000 --out models/competitive.pt
python train.py --mode vdn         --lambda 0.5 --episodes 3000 --out models/coop_mid.pt
python train.py --mode vdn         --lambda 1.0 --episodes 3000 --out models/coop_full.pt
# Phase 6 stretch:
python train.py --mode qmix        --lambda 1.0 --episodes 3000 --out models/qmix.pt
python train.py --mode independent --lambda-conditioned --episodes 3000 --out models/adaptive.pt
```

Each run writes weights + a reward-curve CSV/PNG to `models/`.

**Phase 6 (stretch, innovation marks):**
- **QMIX** — a monotonic mixing network (hypernetworks over a centralized state)
  as an advanced cooperative mode; monotonicity keeps execution decentralized.
  Saves as decentralized per-agent nets, so it loads like any other regime.
- **Adaptive (λ-conditioned)** — one policy trained with λ randomized per episode
  and fed into the observation, so the cooperation slider is *continuous* (a
  single net spans competitive → cooperative). Selectable in the app's **Policy**
  dropdown alongside QMIX.

## Checks & scripts

```bash
python scripts/random_rollout.py          # Phase 1: random-policy sanity rollout
python scripts/compare_regimes.py         # Phase 3: regime comparison on matched seeds
python scripts/check_game_theory.py       # Phase 4: Nash / Shapley / fairness acceptance
```

## Layout

```
env/disaster_env.py      Markov-game environment (grid, incidents, shared pool)
agents/dqn.py            QNet, replay buffers, DQNAgent
agents/qmix.py           QMIX monotonic mixing network (stretch)
agents/trainer.py        CTDE trainer (independent / VDN / QMIX, λ-conditioning)
game_theory/             bargaining.py (Nash), shapley.py (exact), fairness.py
train.py                 trains a regime, logs the reward curve
app/engine.py            inference/replay + GT + metrics for the app
app/streamlit_app.py     the dashboard
models/                  saved nets + reward curves
```

## Note on the cooperative-vs-competitive contrast

With this environment the regimes are close on raw team performance: independent
DQN already coordinates well, pool contention is intermittent, and per-agency
payoffs are largely fixed by role structure (rescue only ever performs the
TRAPPED middle stage). The game-theory layer's clear, load-bearing contributions
are therefore **principled resource allocation** (Nash bargaining split of the
contested pool) and **fair credit attribution** (exact Shapley value, which
correctly credits enabler roles). A sharper headline contrast would require
re-tuning the environment so the contested pool is the dominant bottleneck and
retraining the regimes (see PLAN §8 mitigations).

## Deploy (Streamlit Community Cloud)

Push to GitHub and point Streamlit Cloud at `app/streamlit_app.py`. Networks are
small ([128,128]) and run on CPU; `models/*.pt` must be committed.

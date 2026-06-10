"""Disaster Response Coordination Simulator — Streamlit dashboard (Phase 5).

The deliverable (PLAN section 7): three sliders drive a saved multi-agent
policy + the game-theory allocation layer; four outputs visualize coordination,
strategy evolution, payoff distribution, and performance. Inference/replay only
— nothing trains here (PLAN section 8).

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.engine import (REGIMES, available_regimes, model_path,  # noqa: E402
                        regime_for_lambda, run_episode, sensitivity_grid)
from agents import load_policy                                   # noqa: E402
from env import AGENCIES                                         # noqa: E402

SEV_COLORS = {1: "#2ca02c", 2: "#ff7f0e", 3: "#d62728"}
AGENCY_COLORS = {"medical": "#1f77b4", "rescue": "#9467bd", "logistics": "#8c564b"}

st.set_page_config(page_title="Disaster Response MARL Simulator", layout="wide")


# ----------------------------------------------------------------- caching ---
@st.cache_resource(show_spinner=False)
def get_policies() -> dict:
    return {r: load_policy(model_path(r))[0] for r in available_regimes()}


@st.cache_data(show_spinner=False)
def cached_episode(regime: str, severity: float, pool: int, seed: int,
                   lam: float, _pols) -> dict:
    return run_episode(regime, severity, pool, seed, lam=lam, policies=_pols)


@st.cache_data(show_spinner=False)
def cached_sensitivity(regime: str, lam: float, _pols) -> dict:
    sev = [0.2, 0.4, 0.6, 0.8, 1.0]
    pools = [2, 4, 6, 8, 10]
    return sensitivity_grid(regime, sev, pools, seeds=(0, 1, 2), lam=lam, policies=_pols)


# ------------------------------------------------------------- grid figure ---
def grid_figure(snapshot: dict) -> go.Figure:
    fig = go.Figure()
    grid = snapshot["grid"]

    # depots
    for a, (dx, dy) in snapshot["depots"].items():
        fig.add_trace(go.Scatter(
            x=[dx], y=[dy], mode="markers+text", text=[a[:3].upper()],
            textposition="bottom center", name=f"{a} depot",
            marker=dict(symbol="square", size=16, color=AGENCY_COLORS[a],
                        line=dict(width=1, color="black")), hoverinfo="text"))

    # assignment lines (depot -> committed incident)
    inc_by_id = {i["id"]: i for i in snapshot["incidents"]}
    for a, comms in snapshot["commitments"].items():
        dx, dy = snapshot["depots"][a]
        for c in comms:
            inc = inc_by_id.get(c["incident_id"])
            if inc is not None:
                fig.add_trace(go.Scatter(
                    x=[dx, inc["x"]], y=[dy, inc["y"]], mode="lines",
                    line=dict(color=AGENCY_COLORS[a], width=1, dash="dot"),
                    showlegend=False, hoverinfo="skip"))

    # incidents
    sym = {"active": "circle", "resolved": "star", "expired": "x"}
    for status in ("active", "resolved", "expired"):
        xs, ys, cs, txt, sizes = [], [], [], [], []
        for i in snapshot["incidents"]:
            if i["status"] != status:
                continue
            xs.append(i["x"]); ys.append(i["y"])
            cs.append(SEV_COLORS[i["severity"]])
            sizes.append(8 + 5 * i["severity"])
            owner = i["owner"] or "-"
            txt.append(f"{i['type']} sev{i['severity']}<br>stage {i['stage']}/"
                       f"{i['n_stages']} owner:{owner}<br>{i['status']}")
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name=status, text=txt, hoverinfo="text",
                marker=dict(symbol=sym[status], size=sizes, color=cs,
                            line=dict(width=1, color="black"),
                            opacity=0.55 if status != "active" else 0.95)))

    fig.update_layout(
        xaxis=dict(range=[-1, grid], showgrid=True, zeroline=False, dtick=1),
        yaxis=dict(range=[-1, grid], showgrid=True, zeroline=False, dtick=1,
                   scaleanchor="x", scaleratio=1),
        height=520, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        title=f"Step {snapshot['step']} — pool {snapshot['pool_level']}/"
              f"{snapshot['pool_capacity']}")
    return fig


# ------------------------------------------------------------------- sidebar -
st.sidebar.title("Scenario controls")
regimes = available_regimes()
if not regimes:
    st.error("No trained models found in models/. Run train.py first "
             "(competitive.pt, coop_mid.pt, coop_full.pt).")
    st.stop()

severity = st.sidebar.slider("Disaster severity", 0.2, 1.0, 0.7, 0.1,
                             help="Spawn rate and incident severity scale with this.")
pool = st.sidebar.slider("Resource availability (shared pool C)", 2, 12, 6, 1,
                         help="Capacity of the contested shared resource pool.")
lam = st.sidebar.slider("Cooperation incentive (λ)", 0.0, 1.0, 1.0, 0.1,
                        help="Selects the nearest trained regime: "
                             "competitive → cooperative (VDN + bargaining pool).")
seed = st.sidebar.number_input("Seed", 0, 9999, 42, 1)

# Policy family selector (Phase 6 adds QMIX + the λ-conditioned adaptive policy)
policy_opts = ["Auto (λ → nearest VDN regime)"]
if "qmix" in regimes:
    policy_opts.append("QMIX (advanced cooperative)")
if "adaptive" in regimes:
    policy_opts.append("Adaptive (λ-conditioned, continuous)")
policy_choice = st.sidebar.selectbox("Policy", policy_opts)

run = st.sidebar.button("Run scenario", type="primary", width='stretch')

if policy_choice.startswith("QMIX"):
    regime = "qmix"
elif policy_choice.startswith("Adaptive"):
    regime = "adaptive"
else:
    regime = regime_for_lambda(lam)
if regime not in regimes:
    regime = regimes[-1]
st.sidebar.caption(f"Active regime: **{REGIMES[regime][0]}**")

st.title("Disaster Response Coordination Simulator")
st.caption("Multi-agent RL (3 agencies, CTDE) + game-theoretic shared-pool "
           "allocation (Nash bargaining / Shapley). Inference only.")

if not run and "ep" not in st.session_state:
    st.info("Set the three sliders and press **Run scenario**.")
    st.stop()

pols = get_policies()
if run or "ep" not in st.session_state:
    with st.spinner("Rolling out episode…"):
        st.session_state.ep = cached_episode(regime, severity, int(pool),
                                             int(seed), float(lam), pols)
        # competitive baseline on the SAME scenario for side-by-side (Output D)
        st.session_state.cmp = cached_episode("competitive", severity, int(pool),
                                              int(seed), 0.0, pols)
        st.session_state.sens = cached_sensitivity(regime, float(lam), pols)
ep = st.session_state.ep
cmp = st.session_state.cmp
sens = st.session_state.sens

tabA, tabB, tabC, tabD = st.tabs([
    "A · Coordination", "B · Strategy evolution",
    "C · Payoff distribution", "D · Metrics"])

# ===================================================== Output A — dashboard ==
with tabA:
    st.subheader("Coordination dashboard")
    n_steps = len(ep["snapshots"]) - 1
    step = st.slider("Episode step", 0, n_steps, min(n_steps, 0), key="stepA")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(grid_figure(ep["snapshots"][step]),
                        width='stretch')
        st.caption("● active  ★ resolved  ✕ expired — color = severity "
                   "(green/orange/red). Dotted lines: agency → assigned incident.")
    with c2:
        st.markdown("**Pool allocation this step** (demanded → granted)")
        rows = [r for r in ep["alloc_rows"] if r["step"] == step]
        if rows:
            df = pd.DataFrame(rows)[["agency", "demanded", "granted"]]
            st.dataframe(df, hide_index=True, width='stretch')
        else:
            st.caption("No pool demand at this step.")
        st.metric("Active regime", "cooperative" if ep["cooperative"] else "competitive")
        st.metric("Allocator", "Nash bargaining" if ep["cooperative"] else "greedy grab")

# ============================================ Output B — strategy evolution ==
with tabB:
    st.subheader("Strategy evolution under stress & scarcity")
    tl = pd.DataFrame(ep["coop_timeline"])
    cmptl = pd.DataFrame(cmp["coop_timeline"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tl["step"], y=tl["coop_index"], mode="lines",
                             name=ep["label"], line=dict(color="#1f77b4", width=3)))
    fig.add_trace(go.Scatter(x=cmptl["step"], y=cmptl["coop_index"], mode="lines",
                             name=cmp["label"], line=dict(color="#7f7f7f",
                                                          width=2, dash="dash")))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="cooperation index", xaxis_title="step",
                      yaxis=dict(range=[0, 1]),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02),
                      title="Cooperation index = share of handoff (enabling) stage "
                            "completions")
    st.plotly_chart(fig, width='stretch')

    st.markdown("**Sensitivity** — selected regime across severity × pool capacity")
    metric_choice = st.radio("Heatmap metric", ["team_value", "jain"],
                             horizontal=True, key="heat")
    Z = sens[metric_choice]
    heat = go.Figure(data=go.Heatmap(
        z=Z, x=[str(p) for p in sens["pools"]],
        y=[f"{s:.1f}" for s in sens["severities"]],
        colorscale="Viridis", colorbar=dict(title=metric_choice)))
    heat.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                       xaxis_title="pool capacity", yaxis_title="severity",
                       title=f"{metric_choice} across scenarios ({ep['label']})")
    st.plotly_chart(heat, width='stretch')
    st.caption("As severity rises and the pool shrinks, more high-severity "
               "incidents expire — the stress/scarcity pressure.")

# ============================================ Output C — payoff distribution =
with tabC:
    st.subheader("Payoff distribution — Shapley credit vs Nash bargaining split")
    phi = ep["shapley"]
    units = ep["cum_units"]
    phi_tot = sum(phi.values()) or 1.0
    unit_tot = sum(units.values()) or 1.0
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Shapley credit (share of team value)",
                         x=list(AGENCIES),
                         y=[phi[a] / phi_tot for a in AGENCIES],
                         marker_color="#1f77b4"))
    fig.add_trace(go.Bar(name="Nash bargaining split (share of pool units)",
                         x=list(AGENCIES),
                         y=[units[a] / unit_tot for a in AGENCIES],
                         marker_color="#2ca02c"))
    fig.update_layout(barmode="group", height=380,
                      yaxis_title="share", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, width='stretch')
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**Shapley value** φᵢ (exact, n=3 → 8 coalitions)")
        st.dataframe(pd.DataFrame({"agency": list(AGENCIES),
                                   "phi": [round(phi[a], 1) for a in AGENCIES]}),
                     hide_index=True, width='stretch')
        st.caption(f"Σφ = {sum(phi.values()):.0f} = team value (efficiency). "
                   "Rescue is credited only via TRAPPED handoffs, so its share is "
                   "structurally small.")
    with cc2:
        st.markdown("**Pool units received** (cumulative, this episode)")
        st.dataframe(pd.DataFrame({"agency": list(AGENCIES),
                                   "units": [units[a] for a in AGENCIES]}),
                     hide_index=True, width='stretch')

# ===================================================== Output D — metrics ====
with tabD:
    st.subheader("Performance — competitive vs cooperative (same scenario)")
    st.caption("Honest framing: with this environment the regimes are close on "
               "raw performance; the game-theory layer's clear contributions are "
               "*fair credit attribution* (Shapley) and *principled pool "
               "allocation* (Nash bargaining).")

    def metric_block(col, data, title):
        col.markdown(f"#### {title}")
        m = data["metrics"]
        rt = m["response_time"]["overall"]
        col.metric("Team value", f"{m['team_value']:.0f}")
        col.metric("Resolved / Expired", f"{m['n_resolved']} / {m['n_expired']}")
        col.metric("Jain's fairness index", f"{m['jain']:.3f}")
        col.metric("Mean response time", f"{rt:.1f}" if rt else "—")
        util = m["utilization"]
        col.markdown("**Utilization**")
        col.dataframe(pd.DataFrame({"agency": list(AGENCIES),
                                    "util": [round(util[a], 2) for a in AGENCIES]}),
                      hide_index=True, width='stretch')

    d1, d2 = st.columns(2)
    metric_block(d1, cmp, "Competitive (greedy pool)")
    metric_block(d2, ep, ep["label"])

    rtc = cmp["metrics"]["response_time"]["by_severity"]
    rte = ep["metrics"]["response_time"]["by_severity"]
    st.markdown("**Mean response time by severity**")
    st.dataframe(pd.DataFrame({
        "severity": [1, 2, 3],
        "competitive": [rtc.get(s) for s in (1, 2, 3)],
        ep["regime"]: [rte.get(s) for s in (1, 2, 3)],
    }), hide_index=True, width='stretch')

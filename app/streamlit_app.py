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

# ═══════════════════════════════════════════════════════════════════════════════
# Design System
# ═══════════════════════════════════════════════════════════════════════════════

# -- Color palette (curated, harmonious, dark-mode optimized) --
PALETTE = {
    "bg":           "#0E1117",
    "surface":      "#161B22",
    "surface2":     "#1C2333",
    "border":       "#30363D",
    "text":         "#E6EDF3",
    "text_dim":     "#8B949E",
    "accent":       "#58A6FF",
    "accent_glow":  "rgba(88,166,255,0.15)",
    "success":      "#3FB950",
    "warning":      "#D29922",
    "danger":       "#F85149",
    "purple":       "#BC8CFF",
    "cyan":         "#79C0FF",
}

# -- Agency colors (vivid, accessible, consistent) --
AGENCY_COLORS = {
    "medical":   "#58A6FF",   # Blue
    "rescue":    "#BC8CFF",   # Purple
    "logistics": "#F0883E",   # Orange
}
AGENCY_ICONS = {
    "medical":   "🏥",
    "rescue":    "🚒",
    "logistics": "📦",
}

# -- Severity colors (traffic-light, accessible) --
SEV_COLORS = {1: "#3FB950", 2: "#D29922", 3: "#F85149"}
SEV_LABELS = {1: "Low", 2: "Medium", 3: "High"}

# -- Plotly chart template (dark, consistent, premium) --
CHART_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,27,34,0.6)",
    font=dict(family="Inter, -apple-system, sans-serif", color=PALETTE["text"], size=13),
    title_font=dict(size=15, color=PALETTE["text"]),
    xaxis=dict(gridcolor="rgba(48,54,61,0.5)", zerolinecolor="rgba(48,54,61,0.5)"),
    yaxis=dict(gridcolor="rgba(48,54,61,0.5)", zerolinecolor="rgba(48,54,61,0.5)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    margin=dict(l=16, r=16, t=48, b=16),
    hoverlabel=dict(bgcolor=PALETTE["surface2"], bordercolor=PALETTE["border"],
                    font_color=PALETTE["text"]),
)


def styled_figure(**kwargs) -> go.Figure:
    """Create a pre-styled Plotly figure with our dark theme."""
    fig = go.Figure(**kwargs)
    fig.update_layout(**CHART_TEMPLATE)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Page Config & Custom CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RDMU — Disaster Response Simulator",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Import premium font ─────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root overrides ──────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ── Main background ─────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(145deg, #0E1117 0%, #0D1525 50%, #0E1117 100%);
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161B22 0%, #0D1117 100%);
    border-right: 1px solid rgba(48,54,61,0.6);
}
section[data-testid="stSidebar"] .stMarkdown h1 {
    font-size: 1.15rem !important;
    letter-spacing: 0.02em;
    color: #E6EDF3;
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0px;
    background: rgba(22,27,34,0.5);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(48,54,61,0.4);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 500;
    font-size: 0.88rem;
    letter-spacing: 0.01em;
    color: #8B949E;
    transition: all 0.25s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(88,166,255,0.15) 0%, rgba(188,140,255,0.10) 100%) !important;
    color: #58A6FF !important;
    border: none !important;
    box-shadow: 0 0 20px rgba(88,166,255,0.08);
}

/* ── Metric cards ────────────────────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(22,27,34,0.8) 0%, rgba(28,35,51,0.6) 100%);
    border: 1px solid rgba(48,54,61,0.5);
    border-radius: 12px;
    padding: 16px 20px;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(88,166,255,0.3);
    box-shadow: 0 4px 20px rgba(88,166,255,0.06);
    transform: translateY(-1px);
}
div[data-testid="stMetric"] label {
    color: #8B949E !important;
    font-weight: 500;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #E6EDF3 !important;
    font-weight: 600;
    font-size: 1.6rem;
}

/* ── Dataframes ──────────────────────────────────────────────────────── */
.stDataFrame {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid rgba(48,54,61,0.5);
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #58A6FF 0%, #BC8CFF 100%);
    border: none;
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: 0.02em;
    padding: 12px 28px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(88,166,255,0.2);
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 25px rgba(88,166,255,0.35);
    transform: translateY(-1px);
}

/* ── Slider ──────────────────────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] [role="slider"] {
    background: #58A6FF !important;
    border: 2px solid #58A6FF !important;
}
.stSlider [data-baseweb="slider"] div[data-testid="stTickBarMin"],
.stSlider [data-baseweb="slider"] div[data-testid="stTickBarMax"] {
    color: #8B949E;
}

/* ── Section dividers ────────────────────────────────────────────────── */
hr {
    border-color: rgba(48,54,61,0.4) !important;
    margin: 1.5rem 0 !important;
}

/* ── Hero section ────────────────────────────────────────────────────── */
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #58A6FF 0%, #BC8CFF 50%, #F0883E 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
    line-height: 1.2;
}
.hero-subtitle {
    color: #8B949E;
    font-size: 0.92rem;
    line-height: 1.5;
    font-weight: 400;
}

/* ── Info cards (glassmorphism) ───────────────────────────────────────── */
.glass-card {
    background: linear-gradient(135deg, rgba(22,27,34,0.7) 0%, rgba(28,35,51,0.5) 100%);
    border: 1px solid rgba(48,54,61,0.5);
    border-radius: 14px;
    padding: 20px 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
}
.glass-card h4 {
    color: #E6EDF3;
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 8px;
}

/* ── Status badge ────────────────────────────────────────────────────── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.badge-coop {
    background: rgba(63,185,80,0.12);
    color: #3FB950;
    border: 1px solid rgba(63,185,80,0.25);
}
.badge-comp {
    background: rgba(248,81,73,0.12);
    color: #F85149;
    border: 1px solid rgba(248,81,73,0.25);
}

/* ── Section header ──────────────────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 0.8rem;
}
.section-icon {
    font-size: 1.3rem;
}
.section-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #E6EDF3;
    letter-spacing: -0.01em;
}
.section-desc {
    color: #8B949E;
    font-size: 0.82rem;
    line-height: 1.5;
    margin-bottom: 1rem;
}

/* ── Tooltip/caption polish ──────────────────────────────────────────── */
.stCaption, .caption {
    color: #6E7681 !important;
    font-size: 0.78rem;
}

/* ── Remove Streamlit branding ───────────────────────────────────────── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* ── Expander styling ────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: rgba(22,27,34,0.6);
    border-radius: 10px;
    border: 1px solid rgba(48,54,61,0.4);
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Caching
# ═══════════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════════
# Chart Builders
# ═══════════════════════════════════════════════════════════════════════════════

def grid_figure(snapshot: dict) -> go.Figure:
    """Render the spatial coordination grid with premium styling."""
    fig = styled_figure()
    grid = snapshot["grid"]

    # Subtle grid background
    fig.update_layout(
        xaxis=dict(range=[-0.5, grid - 0.5], showgrid=True, zeroline=False, dtick=1,
                   gridcolor="rgba(48,54,61,0.3)", tickfont=dict(size=10, color="#6E7681")),
        yaxis=dict(range=[-0.5, grid - 0.5], showgrid=True, zeroline=False, dtick=1,
                   scaleanchor="x", scaleratio=1,
                   gridcolor="rgba(48,54,61,0.3)", tickfont=dict(size=10, color="#6E7681")),
        height=540,
        title=dict(
            text=f"<b>Step {snapshot['step']}</b>  ·  "
                 f"Pool <b>{snapshot['pool_level']}</b>/{snapshot['pool_capacity']}",
            font=dict(size=14),
        ),
    )

    # Depots (agency headquarters)
    for a, (dx, dy) in snapshot["depots"].items():
        fig.add_trace(go.Scatter(
            x=[dx], y=[dy], mode="markers+text",
            text=[f" {AGENCY_ICONS.get(a, '◼')} {a.upper()} "],
            textposition="bottom center",
            textfont=dict(size=10, color=AGENCY_COLORS[a], family="Inter"),
            name=f"{a} depot",
            marker=dict(symbol="diamond", size=18, color=AGENCY_COLORS[a],
                        line=dict(width=2, color=PALETTE["bg"]),
                        opacity=0.95),
            hoverinfo="text",
            hovertext=f"<b>{a.title()} HQ</b><br>Position: ({dx}, {dy})"))

    # Assignment lines (depot → committed incident)
    inc_by_id = {i["id"]: i for i in snapshot["incidents"]}
    for a, comms in snapshot["commitments"].items():
        dx, dy = snapshot["depots"][a]
        for c in comms:
            inc = inc_by_id.get(c["incident_id"])
            if inc is not None:
                fig.add_trace(go.Scatter(
                    x=[dx, inc["x"]], y=[dy, inc["y"]], mode="lines",
                    line=dict(color=AGENCY_COLORS[a], width=1.5, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                    opacity=0.5))

    # Incidents
    sym_map = {"active": "circle", "resolved": "star", "expired": "x"}
    status_colors = {
        "active": dict(opacity=0.95),
        "resolved": dict(opacity=0.5),
        "expired": dict(opacity=0.35),
    }
    for status in ("active", "resolved", "expired"):
        xs, ys, cs, txt, sizes = [], [], [], [], []
        for i in snapshot["incidents"]:
            if i["status"] != status:
                continue
            xs.append(i["x"]); ys.append(i["y"])
            cs.append(SEV_COLORS[i["severity"]])
            sizes.append(10 + 5 * i["severity"])
            owner = i["owner"] or "unassigned"
            txt.append(
                f"<b>{i['type'].title()}</b> — Severity {i['severity']}<br>"
                f"Stage {i['stage']}/{i['n_stages']}<br>"
                f"Owner: {owner}<br>"
                f"Status: <b>{i['status'].upper()}</b>"
            )
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                name=f"{'●' if status == 'active' else '★' if status == 'resolved' else '✕'} {status.title()}",
                text=txt, hoverinfo="text",
                marker=dict(symbol=sym_map[status], size=sizes, color=cs,
                            line=dict(width=1.5, color=PALETTE["bg"]),
                            **status_colors[status])))

    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center",
                    font=dict(size=11)))
    return fig


def coop_evolution_chart(ep: dict, cmp: dict) -> go.Figure:
    """Cooperation index over time — dual trace with fill."""
    tl = pd.DataFrame(ep["coop_timeline"])
    cmptl = pd.DataFrame(cmp["coop_timeline"])
    fig = styled_figure()
    fig.add_trace(go.Scatter(
        x=cmptl["step"], y=cmptl["coop_index"], mode="lines",
        name=cmp["label"],
        line=dict(color="#6E7681", width=2, dash="dash"),
        hovertemplate="Step %{x}<br>Coop Index: %{y:.3f}<extra>Competitive</extra>"))
    fig.add_trace(go.Scatter(
        x=tl["step"], y=tl["coop_index"], mode="lines",
        name=ep["label"],
        line=dict(color=PALETTE["accent"], width=3),
        fill="tozeroy", fillcolor="rgba(88,166,255,0.08)",
        hovertemplate="Step %{x}<br>Coop Index: %{y:.3f}<extra>Selected</extra>"))
    fig.update_layout(
        height=360,
        yaxis_title="Cooperation Index", xaxis_title="Episode Step",
        yaxis=dict(range=[0, 1], tickformat=".1f"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        title=dict(text="<b>Cooperation Index</b>  ·  Share of handoff stage completions"),
    )
    return fig


def sensitivity_heatmap(sens: dict, metric: str, label: str) -> go.Figure:
    """Severity × pool heatmap with custom colorscale."""
    Z = sens[metric]
    colorscale = "Plasma" if metric == "team_value" else "Viridis"
    fig = styled_figure(data=go.Heatmap(
        z=Z,
        x=[str(p) for p in sens["pools"]],
        y=[f"{s:.1f}" for s in sens["severities"]],
        colorscale=colorscale,
        colorbar=dict(
            title=dict(text=metric.replace("_", " ").title(), font=dict(size=12)),
            tickfont=dict(size=10),
            thickness=14,
            len=0.9,
        ),
        hovertemplate="Pool: %{x}<br>Severity: %{y}<br>Value: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=380,
        xaxis_title="Pool Capacity", yaxis_title="Severity",
        title=dict(
            text=f"<b>{metric.replace('_', ' ').title()}</b>  ·  {label}"),
    )
    return fig


def payoff_chart(ep: dict) -> go.Figure:
    """Grouped bar chart for Shapley vs Nash bargaining split."""
    phi = ep["shapley"]
    units = ep["cum_units"]
    phi_tot = sum(phi.values()) or 1.0
    unit_tot = sum(units.values()) or 1.0
    agencies = list(AGENCIES)

    fig = styled_figure()
    fig.add_trace(go.Bar(
        name="Shapley Credit",
        x=[f"{AGENCY_ICONS[a]}  {a.title()}" for a in agencies],
        y=[phi[a] / phi_tot for a in agencies],
        marker=dict(
            color=[AGENCY_COLORS[a] for a in agencies],
            line=dict(width=0),
            opacity=0.85,
        ),
        hovertemplate="%{x}<br>Share: %{y:.1%}<extra>Shapley</extra>",
    ))
    fig.add_trace(go.Bar(
        name="Nash Bargaining Split",
        x=[f"{AGENCY_ICONS[a]}  {a.title()}" for a in agencies],
        y=[units[a] / unit_tot for a in agencies],
        marker=dict(
            color=[AGENCY_COLORS[a] for a in agencies],
            line=dict(width=2, color=PALETTE["bg"]),
            opacity=0.45,
            pattern=dict(shape="/", solidity=0.3),
        ),
        hovertemplate="%{x}<br>Share: %{y:.1%}<extra>Nash</extra>",
    ))
    fig.update_layout(
        barmode="group", height=420,
        yaxis_title="Share", yaxis=dict(tickformat=".0%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        title=dict(text="<b>Payoff Distribution</b>  ·  Shapley Credit vs Nash Bargaining"),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Helper components
# ═══════════════════════════════════════════════════════════════════════════════

def render_kpi_row(metrics: dict, cooperative: bool):
    """Render a row of glassmorphism KPI cards at the top."""
    m = metrics
    rt = m["response_time"]["overall"]
    cols = st.columns(5)
    with cols[0]:
        st.metric("Team Value", f"{m['team_value']:.0f}")
    with cols[1]:
        st.metric("Resolved", f"{m['n_resolved']}")
    with cols[2]:
        st.metric("Expired", f"{m['n_expired']}")
    with cols[3]:
        st.metric("Fairness (Jain)", f"{m['jain']:.3f}")
    with cols[4]:
        st.metric("Avg Response", f"{rt:.1f} steps" if rt else "—")


def render_regime_badge(cooperative: bool, regime_label: str):
    """Show a styled badge for the active regime."""
    badge_class = "badge-coop" if cooperative else "badge-comp"
    icon = "🤝" if cooperative else "⚔️"
    mode = "Cooperative" if cooperative else "Competitive"
    st.markdown(
        f'<div style="margin-bottom: 1rem;">'
        f'<span class="status-badge {badge_class}">{icon} {mode}</span>'
        f'<span style="color: #8B949E; font-size: 0.82rem; margin-left: 12px;">'
        f'{regime_label}</span></div>',
        unsafe_allow_html=True)


def section_header(icon: str, title: str, desc: str = ""):
    """Render a styled section header."""
    st.markdown(
        f'<div class="section-header">'
        f'<span class="section-icon">{icon}</span>'
        f'<span class="section-title">{title}</span></div>'
        + (f'<p class="section-desc">{desc}</p>' if desc else ''),
        unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        '<div style="text-align:center; padding: 8px 0 16px 0;">'
        '<span style="font-size: 2rem;">🌐</span><br>'
        '<span style="font-size: 1.1rem; font-weight: 700; '
        'background: linear-gradient(135deg, #58A6FF, #BC8CFF); '
        '-webkit-background-clip: text; -webkit-text-fill-color: transparent;">'
        'RDMU Simulator</span></div>',
        unsafe_allow_html=True)

    st.markdown("---")

    regimes = available_regimes()
    if not regimes:
        st.error("⚠️ No trained models found in `models/`. "
                 "Run `train.py` first.")
        st.stop()

    st.markdown("##### 🎛️ Scenario Parameters")
    st.caption("Adjust these three sliders to create different disaster scenarios, then press Run Simulation.")

    severity = st.slider(
        "Disaster Severity",
        0.2, 1.0, 0.7, 0.1,
        help="Controls how frequently incidents spawn and how severe they are. "
             "Higher values (→1.0) create more frequent, harder incidents — "
             "simulating a more catastrophic disaster. Try 0.3 for mild and 1.0 for extreme.")

    pool = st.slider(
        "Resource Pool Capacity",
        2, 12, 6, 1,
        help="The size of the shared resource pool that all 3 agencies compete for. "
             "Lower values create scarcity — agencies must share limited resources. "
             "Try pool=3 with severity=1.0 to see maximum stress conditions.")

    lam = st.slider(
        "Cooperation Level (λ)",
        0.0, 1.0, 1.0, 0.1,
        help="The key experimental variable. λ=0.0 means fully competitive: "
             "each agency acts selfishly with greedy resource grabbing. "
             "λ=1.0 means fully cooperative: agencies use VDN (Value Decomposition "
             "Network) with Nash bargaining for fair resource allocation. "
             "Middle values use a mixed regime.")

    st.markdown("---")
    st.markdown("##### ⚙️ Advanced Settings")

    seed = st.number_input("Random Seed", 0, 9999, 42, 1,
                           help="Controls randomness. Same seed + same parameters = "
                                "same results. Change the seed to see different "
                                "random incident placements.")

    # Policy family selector
    policy_opts = ["Auto (λ → nearest VDN regime)"]
    if "qmix" in regimes:
        policy_opts.append("QMIX (advanced cooperative)")
    if "adaptive" in regimes:
        policy_opts.append("Adaptive (λ-conditioned)")
    policy_choice = st.selectbox("Policy Architecture", policy_opts,
                                 help="Which neural network architecture the agents use. "
                                      "'Auto' selects the best VDN model based on your λ slider. "
                                      "QMIX uses a more advanced mixing network. "
                                      "Adaptive uses a single policy trained across all λ values.")

    st.markdown("---")

    run = st.button("▶  Run Simulation", type="primary", use_container_width=True)

    st.caption("☝️ Click this after adjusting sliders to run a new simulation episode.")

    if policy_choice.startswith("QMIX"):
        regime = "qmix"
    elif policy_choice.startswith("Adaptive"):
        regime = "adaptive"
    else:
        regime = regime_for_lambda(lam)
    if regime not in regimes:
        regime = regimes[-1]

    # Regime info
    st.markdown(
        f'<div class="glass-card" style="margin-top: 12px;">'
        f'<h4 style="margin: 0 0 4px 0; font-size: 0.78rem; text-transform: uppercase; '
        f'letter-spacing: 0.06em; color: #8B949E;">Active Policy</h4>'
        f'<p style="margin: 0; color: #E6EDF3; font-size: 0.88rem; font-weight: 500;">'
        f'{REGIMES[regime][0]}</p></div>',
        unsafe_allow_html=True)

    st.markdown("---")

    # About This Project
    with st.expander("ℹ️ About This Project"):
        st.markdown("""
**Resource Disaster Management Unit (RDMU) Simulator**

This application demonstrates a **Multi-Agent Reinforcement Learning (MARL)** 
system for coordinating disaster response across three agencies:

- 🏥 **Medical** — handles medical emergencies
- 🚒 **Rescue** — handles trapped-person rescues
- 📦 **Logistics** — handles supply and infrastructure

**Key Concepts:**
- **CTDE** (Centralized Training, Decentralized Execution): agents train 
  together but act independently at runtime
- **VDN** (Value Decomposition Network): decomposes team value into individual 
  agent contributions
- **QMIX**: advanced monotonic mixing of agent Q-values
- **Nash Bargaining**: game-theoretic fair allocation of shared resources
- **Shapley Values**: credit attribution measuring each agent's marginal 
  contribution

The system was trained with **3,000 episodes** of domain-randomized scenarios 
and saved for inference-only replay in this dashboard.
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# Hero Header
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    '<p class="hero-title">Disaster Response Coordination Simulator</p>'
    '<p class="hero-subtitle">'
    'Multi-Agent Reinforcement Learning (3 agencies, CTDE) · '
    'Game-Theoretic Allocation (Nash Bargaining / Shapley Values) · '
    'Inference-Only Dashboard</p>',
    unsafe_allow_html=True)

st.markdown("")  # spacer

# ═══════════════════════════════════════════════════════════════════════════════
# Main Content
# ═══════════════════════════════════════════════════════════════════════════════

if not run and "ep" not in st.session_state:
    # Landing state — comprehensive guide for the professor
    st.markdown("---")

    # Step-by-step guide
    st.markdown(
        '<div class="glass-card">'
        '<h4>📖 How to Use This Simulator</h4>'
        '<p style="color: #8B949E; font-size: 0.88rem; margin: 0; line-height: 1.7;">'
        'This dashboard lets you explore how <b>multi-agent reinforcement learning (MARL)</b> '
        'agents coordinate during disaster response, and how <b>game-theoretic mechanisms</b> '
        '(Nash Bargaining, Shapley Values) improve fairness and resource allocation. '
        'Follow the steps below to run your first simulation.</p></div>',
        unsafe_allow_html=True)

    st.markdown("")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="glass-card" style="min-height: 220px;">'
            '<h4>Step 1 · 🎛️ Configure</h4>'
            '<p style="color: #8B949E; font-size: 0.84rem; margin: 0; line-height: 1.6;">'
            'Use the <b>sidebar on the left</b> to set three key parameters:<br><br>'
            '• <b>Disaster Severity</b> (0.2–1.0): How catastrophic the scenario is<br>'
            '• <b>Resource Pool</b> (2–12): Shared resources agencies compete for<br>'
            '• <b>Cooperation λ</b> (0–1): Competitive ↔ Cooperative slider</p></div>',
            unsafe_allow_html=True)
    with c2:
        st.markdown(
            '<div class="glass-card" style="min-height: 220px;">'
            '<h4>Step 2 · ▶️ Run Simulation</h4>'
            '<p style="color: #8B949E; font-size: 0.84rem; margin: 0; line-height: 1.6;">'
            'Click the <b>"▶ Run Simulation" button</b> in the sidebar. '
            'The system will:<br><br>'
            '• Run a full 60-step episode with trained RL agents<br>'
            '• Run the same scenario in competitive mode for comparison<br>'
            '• Compute sensitivity analysis across parameters</p></div>',
            unsafe_allow_html=True)
    with c3:
        st.markdown(
            '<div class="glass-card" style="min-height: 220px;">'
            '<h4>Step 3 · 📊 Explore Results</h4>'
            '<p style="color: #8B949E; font-size: 0.84rem; margin: 0; line-height: 1.6;">'
            'Navigate the <b>four tabs</b> to analyze results:<br><br>'
            '• <b>Coordination Map</b>: Spatial grid with agent assignments<br>'
            '• <b>Strategy Evolution</b>: How cooperation changes over time<br>'
            '• <b>Payoff Distribution</b>: Fair credit and resource splits<br>'
            '• <b>Performance Metrics</b>: Side-by-side comparison</p></div>',
            unsafe_allow_html=True)

    st.markdown("")

    # Suggested experiments
    with st.expander("🔬 Suggested Experiments to Try", expanded=True):
        st.markdown("""
| Experiment | Settings | What to Observe |
|:-----------|:---------|:----------------|
| **Cooperation vs Competition** | Set severity=0.7, pool=6. Run with λ=0.0 then λ=1.0 | Compare fairness (Jain index) and team value in the **Performance Metrics** tab |
| **Scarcity Stress Test** | Set severity=1.0, pool=3, λ=1.0 | Watch how agents handle extreme resource competition in the **Coordination Map** |
| **Fair Resource Sharing** | Set pool=6, λ=1.0 | Check the **Payoff Distribution** tab — Nash bargaining allocates pool units proportionally |
| **Mild Scenario** | Set severity=0.2, pool=12, λ=0.5 | A low-stress baseline — most incidents should be resolved |
| **Sensitivity Sweep** | Any settings, then check Tab B | The heatmap shows how performance degrades across severity × pool combinations |
        """)

    # Key terminology
    with st.expander("📚 Key Terminology"):
        st.markdown("""
| Term | Meaning |
|:-----|:--------|
| **Team Value** | Total points earned by all agencies together. Higher = better coordination |
| **Jain's Fairness Index** | 0 to 1 measure of how equally rewards are distributed. 1.0 = perfectly fair |
| **Cooperation Index** | Fraction of multi-stage incidents where agencies handed off work to each other |
| **Shapley Value (φ)** | Game-theory measure of each agency's marginal contribution to the team |
| **Nash Bargaining** | A fair division mechanism from game theory for splitting contested resources |
| **VDN** | Value Decomposition Network — decomposes team Q-value into per-agent Q-values |
| **QMIX** | Advanced mixer that learns a monotonic combination of agent Q-values |
| **CTDE** | Centralized Training, Decentralized Execution — agents train together but act alone |
| **Incidents** | Disaster events (medical, rescue, logistics) that spawn on the grid |
| **Severity (1-3)** | How urgent an incident is. Severity 3 = most critical, gives most reward |
| **Pool** | A shared resource bank. Agencies request units; the allocator decides who gets what |
        """)

    st.info("👈  Configure the scenario parameters in the sidebar and press "
            "**▶ Run Simulation** to begin.", icon="🚀")
    st.stop()


# ── Run simulation ───────────────────────────────────────────────────────────
pols = get_policies()
if run or "ep" not in st.session_state:
    with st.spinner("🔄 Running simulation episode…"):
        st.session_state.ep = cached_episode(regime, severity, int(pool),
                                             int(seed), float(lam), pols)
        st.session_state.cmp = cached_episode("competitive", severity, int(pool),
                                              int(seed), 0.0, pols)
        st.session_state.sens = cached_sensitivity(regime, float(lam), pols)

ep = st.session_state.ep
cmp = st.session_state.cmp
sens = st.session_state.sens


# ── Top KPI Row ──────────────────────────────────────────────────────────────
render_regime_badge(ep["cooperative"], ep["label"])
render_kpi_row(ep["metrics"], ep["cooperative"])
st.markdown("")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tabA, tabB, tabC, tabD = st.tabs([
    "🗺️  Coordination Map",
    "📈  Strategy Evolution",
    "💰  Payoff Distribution",
    "📊  Performance Metrics",
])


# ═════════════════════════════════════════════ Tab A — Coordination Dashboard
with tabA:
    section_header("🗺️", "Coordination Dashboard",
                   "Real-time spatial view of agency depots, active incidents, "
                   "and resource assignments across the disaster grid.")

    with st.expander("❓ How to read this tab", expanded=False):
        st.markdown("""
**What you're seeing:** A 10×10 grid representing the disaster zone. Each step 
of the episode is like one "turn" in the simulation.

**Controls:**
- **Episode Step slider**: Drag to scrub through the 60-step episode. Watch how 
  incidents appear, get assigned to agencies, and get resolved or expire.

**On the map:**
- **◆ Diamonds** = Agency headquarters (depots): 🏥 Medical (blue), 🚒 Rescue (purple), 📦 Logistics (orange)
- **● Circles** = Active incidents needing attention (color = severity)
- **★ Stars** = Successfully resolved incidents
- **✕ Crosses** = Expired incidents (agencies failed to respond in time)
- **Dotted lines** = Current assignments (which agency is handling which incident)
- **Hover** over any marker for detailed information

**On the right panel:**
- **Pool Allocation** table shows how many resource units each agency requested (demanded) vs received (granted)
- **Incident Summary** shows counts at the current step
        """)

    n_steps = len(ep["snapshots"]) - 1
    step = st.slider("Episode Step", 0, n_steps, min(n_steps, 0), key="stepA",
                     help="Drag this slider to step through the episode timeline. "
                          "Each step represents one decision cycle for all agents.")

    col_map, col_info = st.columns([3, 2])

    with col_map:
        st.plotly_chart(grid_figure(ep["snapshots"][step]), width='stretch')
        st.caption("◆ Depot  ● Active  ★ Resolved  ✕ Expired — "
                   "Color indicates severity (🟢 low / 🟡 medium / 🔴 high). "
                   "Dotted lines show agency → incident assignments. "
                   "Hover over any element for details.")

    with col_info:
        snap = ep["snapshots"][step]

        # Pool allocation table
        section_header("📋", "Pool Allocation")
        rows = [r for r in ep["alloc_rows"] if r["step"] == step]
        if rows:
            df = pd.DataFrame(rows)[["agency", "demanded", "granted"]]
            df["agency"] = df["agency"].apply(
                lambda a: f"{AGENCY_ICONS.get(a, '')} {a.title()}")
            df.columns = ["Agency", "Demanded", "Granted"]
            st.dataframe(df, hide_index=True, width='stretch')
        else:
            st.caption("No pool demand at this step.")

        st.markdown("")

        # Step stats
        m1, m2 = st.columns(2)
        with m1:
            allocator = "Nash Bargaining" if ep["cooperative"] else "Greedy Grab"
            st.metric("Allocator", allocator)
        with m2:
            pool_pct = (snap["pool_level"] / snap["pool_capacity"] * 100
                        if snap["pool_capacity"] else 0)
            st.metric("Pool Utilization", f"{pool_pct:.0f}%")

        # Incident summary at this step
        st.markdown("")
        section_header("📍", "Incident Summary")
        active = sum(1 for i in snap["incidents"] if i["status"] == "active")
        resolved = sum(1 for i in snap["incidents"] if i["status"] == "resolved")
        expired = sum(1 for i in snap["incidents"] if i["status"] == "expired")
        i1, i2, i3 = st.columns(3)
        i1.metric("Active", active)
        i2.metric("Resolved", resolved)
        i3.metric("Expired", expired)


# ═════════════════════════════════════════════ Tab B — Strategy Evolution
with tabB:
    section_header("📈", "Strategy Evolution Under Stress & Scarcity",
                   "Tracks how cooperation evolves as agents face increasing "
                   "resource pressure throughout the episode.")

    with st.expander("❓ How to read this tab", expanded=False):
        st.markdown("""
**Cooperation Index Chart (top):**
- The **blue line** shows your selected regime's cooperation level over time
- The **gray dashed line** shows the competitive baseline on the same scenario
- **Cooperation index** = fraction of incident stages completed via inter-agency 
  handoff (e.g., medical stabilizing a patient before rescue extracts them)
- Higher cooperation index → agencies are working together more effectively
- The shaded area under the blue line helps visualize cumulative cooperation

**Sensitivity Heatmap (bottom):**
- Shows how performance varies across a grid of **severity** (rows) × **pool capacity** (columns)
- **Brighter/warmer colors** = better performance (higher team value or fairness)
- Use the **radio buttons** to switch between Team Value and Jain's Fairness metrics
- This reveals the "sweet spot" where cooperation matters most (typically high severity + low pool)
        """)

    st.plotly_chart(coop_evolution_chart(ep, cmp), width='stretch')

    st.markdown("---")

    section_header("🌡️", "Sensitivity Analysis",
                   "Heatmap across severity × pool capacity dimensions, "
                   "averaged over multiple seeds.")

    metric_choice = st.radio(
        "Heatmap Metric",
        ["team_value", "jain"],
        horizontal=True,
        key="heat",
        format_func=lambda x: "Team Value" if x == "team_value" else "Jain's Fairness",
        help="Toggle between viewing total team performance (Team Value) "
             "or fairness of reward distribution (Jain's Fairness Index).",
    )

    st.plotly_chart(
        sensitivity_heatmap(sens, metric_choice, ep["label"]),
        width='stretch')

    st.caption("As severity rises and the pool shrinks, more high-severity "
               "incidents expire — the stress/scarcity pressure effect "
               "demonstrates why cooperation and fair allocation matter.")


# ═════════════════════════════════════════════ Tab C — Payoff Distribution
with tabC:
    section_header("💰", "Payoff Distribution",
                   "Shapley value credit attribution vs Nash bargaining "
                   "resource splits across the three agencies.")

    with st.expander("❓ How to read this tab", expanded=False):
        st.markdown("""
**Bar Chart:**
- **Solid bars** = **Shapley Credit** — how much each agency *contributed* to the 
  team's total value (game-theoretic fair attribution)
- **Hatched bars** = **Nash Bargaining Split** — how many resource pool units each 
  agency *received* via the bargaining mechanism
- Ideally, agencies that contribute more should also receive proportional resources

**Left Table (Shapley Values):**
- φ = each agency's **marginal contribution** to the coalition
- Computed exactly over all 8 possible coalitions (2³ subsets of 3 agents)
- The sum Σφ equals the total team value (a property of Shapley values)

**Right Table (Nash Bargaining):**
- Shows cumulative pool units each agency received during the episode
- In cooperative mode, Nash bargaining ensures fair division; in competitive mode, 
  agencies grab greedily by severity priority
        """)

    st.plotly_chart(payoff_chart(ep), width='stretch')

    col_shap, col_nash = st.columns(2)

    with col_shap:
        st.markdown(
            '<div class="glass-card">'
            '<h4>🎯 Shapley Values  φᵢ</h4>'
            '<p style="color: #8B949E; font-size: 0.82rem; margin-bottom: 12px;">'
            'Exact computation (n=3 → 8 coalitions). Measures each agency\'s '
            'marginal contribution to team value.</p></div>',
            unsafe_allow_html=True)
        phi = ep["shapley"]
        df_shap = pd.DataFrame({
            "Agency": [f"{AGENCY_ICONS[a]} {a.title()}" for a in AGENCIES],
            "φ (Shapley)": [round(phi[a], 1) for a in AGENCIES],
            "Share": [f"{phi[a] / (sum(phi.values()) or 1) * 100:.1f}%" for a in AGENCIES],
        })
        st.dataframe(df_shap, hide_index=True, width='stretch')
        st.caption(
            f"Σφ = {sum(phi.values()):.0f} = team value. "
            "Rescue is credited only via TRAPPED handoffs, so its "
            "share is structurally smaller.")

    with col_nash:
        units = ep["cum_units"]
        st.markdown(
            '<div class="glass-card">'
            '<h4>🤝 Nash Bargaining Allocation</h4>'
            '<p style="color: #8B949E; font-size: 0.82rem; margin-bottom: 12px;">'
            'Cumulative pool units received by each agency over the '
            'episode via the bargaining mechanism.</p></div>',
            unsafe_allow_html=True)
        df_nash = pd.DataFrame({
            "Agency": [f"{AGENCY_ICONS[a]} {a.title()}" for a in AGENCIES],
            "Units Received": [units[a] for a in AGENCIES],
            "Share": [f"{units[a] / (sum(units.values()) or 1) * 100:.1f}%"
                      for a in AGENCIES],
        })
        st.dataframe(df_nash, hide_index=True, width='stretch')


# ═════════════════════════════════════════════ Tab D — Performance Metrics
with tabD:
    section_header("📊", "Performance Comparison",
                   "Side-by-side evaluation of competitive vs cooperative "
                   "strategies on the exact same scenario (same seed).")

    with st.expander("❓ How to read this tab", expanded=False):
        st.markdown("""
**Side-by-side comparison:**
- **Left column** = Competitive regime (λ=0, greedy resource grabbing)
- **Right column** = Your selected cooperative regime
- Both run on the **exact same scenario** (same seed, severity, pool) so the comparison is fair

**Key metrics explained:**
- **Team Value**: Total points scored across all agencies. Higher = better overall coordination
- **Resolved / Expired**: How many incidents were successfully handled vs timed out
- **Jain's Fairness Index**: 0–1 score measuring equality of payoffs. 
  1.0 = perfectly equal, 0.33 = one agency gets everything
- **Mean Response Time**: Average steps from incident spawn to resolution. Lower = faster
- **Agency Utilization**: What fraction of time each agency was actively working on incidents

**Differential Summary (bottom):**
- Shows the Δ (difference) between cooperative and competitive regimes
- Green = cooperative is better, Red = competitive is better
- The game-theory layer's main value is in **fairness** (Jain index) and 
  **principled allocation**, not necessarily raw team value
        """)

    st.markdown(
        '<div class="glass-card">'
        '<p style="color: #8B949E; font-size: 0.85rem; margin: 0;">'
        '💡 <b>Honest framing:</b> In this environment, regimes are close on '
        'raw performance. The game-theory layer\'s clear contributions are '
        '<em>fair credit attribution</em> (Shapley) and <em>principled pool '
        'allocation</em> (Nash bargaining).</p></div>',
        unsafe_allow_html=True)

    d1, d2 = st.columns(2)

    def metric_block(col, data, title, is_selected=False):
        with col:
            accent = PALETTE["accent"] if is_selected else "#6E7681"
            col.markdown(
                f'<div style="border-bottom: 2px solid {accent}; '
                f'padding-bottom: 8px; margin-bottom: 16px;">'
                f'<span style="font-size: 1.05rem; font-weight: 600; color: #E6EDF3;">'
                f'{title}</span></div>',
                unsafe_allow_html=True)

            m = data["metrics"]
            rt = m["response_time"]["overall"]

            st.metric("Team Value", f"{m['team_value']:.0f}")
            st.metric("Resolved / Expired",
                      f"{m['n_resolved']} / {m['n_expired']}")
            st.metric("Jain's Fairness", f"{m['jain']:.3f}")
            st.metric("Mean Response Time",
                      f"{rt:.1f} steps" if rt else "—")

            st.markdown("")
            st.markdown("**Agency Utilization**")
            util = m["utilization"]
            util_df = pd.DataFrame({
                "Agency": [f"{AGENCY_ICONS[a]} {a.title()}" for a in AGENCIES],
                "Utilization": [f"{util[a]:.0%}" for a in AGENCIES],
            })
            st.dataframe(util_df, hide_index=True, width='stretch')

    metric_block(d1, cmp, "⚔️  Competitive (Greedy Pool)", is_selected=False)
    metric_block(d2, ep, f"🤝  {ep['label']}", is_selected=True)

    st.markdown("---")

    # Response time by severity (comparison table)
    section_header("⏱️", "Response Time by Severity")

    rtc = cmp["metrics"]["response_time"]["by_severity"]
    rte = ep["metrics"]["response_time"]["by_severity"]

    rt_data = []
    for s in (1, 2, 3):
        rt_data.append({
            "Severity": f"{SEV_LABELS[s]}  (sev {s})",
            "Competitive": f"{rtc.get(s, 0):.1f}" if rtc.get(s) else "—",
            ep["regime"].replace("_", " ").title():
                f"{rte.get(s, 0):.1f}" if rte.get(s) else "—",
        })

    st.dataframe(pd.DataFrame(rt_data), hide_index=True, width='stretch')

    # Delta summary
    tv_diff = ep["metrics"]["team_value"] - cmp["metrics"]["team_value"]
    jain_diff = ep["metrics"]["jain"] - cmp["metrics"]["jain"]
    sign_tv = "+" if tv_diff >= 0 else ""
    sign_jn = "+" if jain_diff >= 0 else ""
    tv_color = PALETTE["success"] if tv_diff >= 0 else PALETTE["danger"]
    jn_color = PALETTE["success"] if jain_diff >= 0 else PALETTE["danger"]

    st.markdown(
        f'<div class="glass-card" style="margin-top: 16px;">'
        f'<h4 style="margin-bottom: 12px;">📐 Differential Summary</h4>'
        f'<p style="color: #8B949E; font-size: 0.88rem; margin: 4px 0;">'
        f'Team Value Δ: <span style="color: {tv_color}; font-weight: 600;">'
        f'{sign_tv}{tv_diff:.0f}</span> &nbsp;·&nbsp; '
        f'Fairness Δ: <span style="color: {jn_color}; font-weight: 600;">'
        f'{sign_jn}{jain_diff:.3f}</span></p></div>',
        unsafe_allow_html=True)

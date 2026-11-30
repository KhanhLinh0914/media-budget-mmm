"""Interactive budget what-if demo for the marketing mix model.

Run from the project root:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from whatif_engine import NAMES, SPEND, evaluate, moved, normalize, _load_bundle  # noqa: E402

# Meta-style palette
META_BLUE = "#0668E1"
META_BLUE_SOFT = "#4B8EF1"
BG = "#0A0A0B"
CARD = "#242526"
TEXT = "#F5F6F7"
MUTED = "#B0B3B8"
BORDER = "#3A3B3C"
GREEN = "#31A24C"
RED = "#E41E3F"
DONUT_COLORS = ["#0668E1", "#4B8EF1", "#7B61FF", "#56CCF2", "#B0B3B8"]

st.set_page_config(page_title="MMM Budget What-If", layout="wide")

st.markdown(
    f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, #0E141F 0%, {BG} 42%, {BG} 100%);
    }}
    h1 {{
        color: {TEXT} !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px;
    }}
    h3 {{
        color: {TEXT} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stMetricValue"] {{
        color: {META_BLUE_SOFT} !important;
        font-weight: 700 !important;
    }}
    div[data-baseweb="radio"] label {{
        color: {TEXT} !important;
    }}
    .meta-card {{
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        background: {CARD};
        margin-bottom: 0.55rem;
    }}
    .meta-pill {{
        display: inline-block;
        background: rgba(6, 104, 225, 0.18);
        color: {META_BLUE_SOFT};
        border: 1px solid rgba(6, 104, 225, 0.35);
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model and bootstrap samples (first time only)...")
def get_bundle():
    return _load_bundle()


def half_gauge(value_pct: float, title: str) -> go.Figure:
    """Half-circle (angular) gauge for estimated % revenue change."""
    fill = GREEN if value_pct >= 0 else RED
    # Keep the needle readable for the usual +/- a few percent scenarios
    lo, hi = -8.0, 8.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value_pct,
            number={"suffix": "%", "font": {"size": 28, "color": TEXT}},
            title={"text": title, "font": {"size": 13, "color": MUTED}},
            gauge={
                "shape": "angular",
                "axis": {
                    "range": [lo, hi],
                    "tickwidth": 1,
                    "tickcolor": MUTED,
                    "tickfont": {"color": MUTED, "size": 10},
                },
                "bar": {"color": fill, "thickness": 0.25},
                "bgcolor": BORDER,
                "borderwidth": 0,
                "steps": [
                    {"range": [lo, 0], "color": "#3A2428"},
                    {"range": [0, hi], "color": "#1F3A2A"},
                ],
            },
        )
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=10),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT},
    )
    return fig


def bootstrap_gauge(prob_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 28, "color": TEXT}},
            title={
                "text": "Bootstrap times this split wins",
                "font": {"size": 13, "color": MUTED},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": MUTED,
                    "tickfont": {"color": MUTED, "size": 10},
                },
                "bar": {"color": META_BLUE, "thickness": 0.25},
                "bgcolor": BORDER,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#2A2B2C"},
                    {"range": [50, 100], "color": "#1A2A40"},
                ],
            },
        )
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=10),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT},
    )
    return fig


def share_donut(shares: dict, title: str) -> go.Figure:
    labels = [NAMES[c] for c in SPEND]
    values = [shares[c] * 100 for c in SPEND]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker={"colors": DONUT_COLORS, "line": {"color": BG, "width": 2}},
            textinfo="percent",
            textfont={"size": 11, "color": TEXT},
            hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": TEXT}, "x": 0.5},
        margin=dict(l=10, r=10, t=40, b=10),
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(font={"color": MUTED, "size": 11}, orientation="h", y=-0.05),
        showlegend=True,
    )
    return fig


def compare_bars(current: dict, shares: dict, change: float, p05: float, p95: float) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Budget shares (%)", "Change vs current"),
        column_widths=[0.58, 0.42],
        horizontal_spacing=0.12,
        vertical_spacing=0.12,
    )
    labels = [NAMES[c] for c in SPEND]
    fig.add_trace(
        go.Bar(
            y=labels,
            x=[current[c] * 100 for c in SPEND],
            name="Current",
            orientation="h",
            marker_color="#3A3B3C",
            opacity=0.95,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=[shares[c] * 100 for c in SPEND],
            name="This split",
            orientation="h",
            marker_color=META_BLUE,
            opacity=0.85,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=["Point estimate"],
            y=[change],
            name="Change",
            marker_color=META_BLUE,
            showlegend=False,
            error_y=dict(
                type="data",
                symmetric=False,
                array=[p95 - change],
                arrayminus=[change - p05],
                color=MUTED,
                thickness=2,
                width=8,
            ),
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        barmode="overlay",
        height=360,
        margin=dict(l=10, r=10, t=70, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT},
        # Legend dưới title, không đè lên subplot title
        legend=dict(
            font={"color": MUTED, "size": 11},
            orientation="h",
            yanchor="bottom",
            y=1.18,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor=BORDER)
    # Đẩy subplot titles xuống một chút, tách khỏi legend
    for ann in fig.layout.annotations:
        ann.font = dict(color=MUTED, size=13)
        ann.y = ann.y - 0.04
    return fig


bundle = get_bundle()
current = bundle["current"]
budget = bundle["budget"]
metrics = bundle["metrics"]

st.markdown("<span class='meta-pill'>Meta-style demo</span>", unsafe_allow_html=True)
st.title("Marketing Mix Model: Budget What-If")
st.caption("Interactive demo on simulated weekly data (Robyn). Not advice for a real budget.")

st.warning(
    "**Disclaimer.** This app uses **simulated** data. Results are model estimates of "
    "**association**, not causal effects. The media model did **not** beat a simpler "
    "model without media on the held-out weeks "
    f"({metrics['media_test_mape']:.1f}% MAPE with media vs "
    f"{metrics['no_media_test_mape']:.1f}% without). Treat the channel estimates as a "
    "demonstration of the method. Bootstrap ranges are also too narrow: they keep the "
    "chosen adstock and saturation settings fixed."
)

left, right = st.columns([1.05, 1.45])

with left:
    st.subheader("Budget split (last 52 weeks)")
    st.write(
        f"Total budget kept fixed at **{budget:,.0f}**. Weekly timing for each channel is "
        "kept; only the share across channels changes."
    )

    presets = {
        "Current split": current,
        "Move 50% of out-of-home to TV": moved(current, "ooh_S", ["tv_S"], 0.5),
        "Move 50% of out-of-home to Search": moved(current, "ooh_S", ["search_S"], 0.5),
        "Move 50% of out-of-home to TV and Search": moved(
            current, "ooh_S", ["tv_S", "search_S"], 0.5
        ),
        "Move 100% of out-of-home to TV and Search": moved(
            current, "ooh_S", ["tv_S", "search_S"], 1.0
        ),
        "Custom sliders": None,
    }
    choice = st.radio("Preset", list(presets.keys()), index=0)

    if choice == "Custom sliders":
        st.caption("Sliders are renormalized to 100% after you change them.")
        raw = {}
        for ch in SPEND:
            raw[ch] = st.slider(
                NAMES[ch],
                min_value=0.0,
                max_value=100.0,
                value=float(round(current[ch] * 100, 1)),
                step=0.5,
                key=f"share_{ch}",
            )
        shares = normalize(raw)
    else:
        shares = presets[choice]
        for ch in SPEND:
            st.markdown(
                f"<div class='meta-card'>"
                f"<b>{NAMES[ch]}</b>"
                f"<span style='float:right;color:{META_BLUE_SOFT};font-weight:700'>"
                f"{shares[ch]*100:.1f}%</span>"
                f"<div style='color:{MUTED};font-size:0.85rem;margin-top:0.3rem'>"
                f"current {current[ch]*100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )

    st.plotly_chart(share_donut(shares, "This split · budget share"), width="stretch")

with right:
    result = evaluate(bundle, shares)

    st.subheader("Estimated 52-week revenue")
    c1, c2, c3 = st.columns(3)
    c1.metric("This split", f"{result['estimated_52wk_revenue']:,.0f}")
    c2.metric(
        "Change vs current",
        f"{result['change']:+,.0f}",
        f"{result['change_pct']:+.2f}%",
    )
    c3.metric(
        "Bootstrap times > 0",
        f"{result['share_boot_positive'] * 100:.0f}%",
        help="Share of 500 block-bootstrap refits where this split beat the current split.",
    )

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            half_gauge(result["change_pct"], "Estimated revenue change"),
            width="stretch",
        )
    with g2:
        st.plotly_chart(
            bootstrap_gauge(result["share_boot_positive"] * 100),
            width="stretch",
        )

    st.write(
        f"5% to 95% bootstrap range for the change: "
        f"**{result['boot_p05']:+,.0f}** to **{result['boot_p95']:+,.0f}**"
    )

    if result["extrapolating"]:
        st.error(
            "This split pushes at least one channel above the highest weekly spend seen "
            "in the data. The model is extrapolating and the estimate is less reliable."
        )
    else:
        st.info("Peak weekly spend for every channel stays within the range seen in the data.")

    st.plotly_chart(
        compare_bars(
            current,
            shares,
            result["change"],
            result["boot_p05"],
            result["boot_p95"],
        ),
        width="stretch",
    )

    peak = pd.DataFrame(
        {
            "Channel": [NAMES[c] for c in SPEND],
            "Peak weekly spend / max ever seen": [
                round(result["peak_ratio"][c], 2) for c in SPEND
            ],
        }
    )
    st.dataframe(peak, hide_index=True, width="stretch")

with st.expander("Model snapshot"):
    st.markdown(
        f"""
- Held-out MAPE, last-week baseline: **{metrics['baseline_last_week']:.1f}%**
- Held-out MAPE, seasonality + competitor sales, **no media**: **{metrics['no_media_test_mape']:.1f}%**
- Held-out MAPE, media + competitor sales (model behind this app): **{metrics['media_test_mape']:.1f}%**
- Bootstrap: 500 refits on blocks of 8 weeks
- Data: Robyn `dt_simulated_weekly` (simulated)
"""
    )

st.caption(
    "Source code: `app.py` + `src/whatif_engine.py`. "
    "Full analysis: `notebooks/MMM_step_by_step.ipynb`."
)

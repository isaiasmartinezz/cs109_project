"""
Lightweight Plotly charts for the new game.
"""
from typing import List
import plotly.graph_objects as go

BG = "rgba(0,0,0,0)"
GRID = "rgba(255,255,255,0.06)"
FONT = "#c0c0c0"


def belief_timeline_chart(
    labels: List[str],
    beliefs: List[float],
) -> go.Figure:
    """Horizontal step chart showing belief evolution."""
    fig = go.Figure()
    x = list(range(len(beliefs)))
    colors = ["#00d4aa" if b < 0.4 else "#ffd93d" if b < 0.65 else "#ff6b6b" for b in beliefs]

    fig.add_trace(go.Scatter(
        x=x, y=[b * 100 for b in beliefs],
        mode="lines+markers+text",
        line=dict(color="#6c5ce7", width=2.5),
        marker=dict(size=10, color=colors),
        text=[f"{b:.0%}" for b in beliefs],
        textposition="top center",
        textfont=dict(size=10, color="#ccc"),
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.15)")

    fig.update_layout(
        height=200, plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=FONT, size=11),
        margin=dict(l=40, r=20, t=10, b=40),
        xaxis=dict(
            tickmode="array", tickvals=x, ticktext=labels,
            gridcolor=GRID, zeroline=False,
        ),
        yaxis=dict(
            range=[0, 105], title="P(outbreak) %",
            gridcolor=GRID, zeroline=False,
        ),
        showlegend=False,
    )
    return fig


def calibration_chart(
    bin_centers: List[float],
    observed_fracs: List[float],
    bin_counts: List[int],
) -> go.Figure:
    """Calibration reliability diagram."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[c * 100 for c in bin_centers],
        y=[f * 100 for f in observed_fracs],
        mode="lines+markers",
        line=dict(color="#6c5ce7", width=2.5),
        marker=dict(size=10),
        text=[f"n={n}" for n in bin_counts],
        hovertemplate="Predicted: %{x:.0f}%<br>Actual: %{y:.0f}%<br>%{text}",
        name="You",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100], mode="lines",
        line=dict(color="rgba(255,255,255,0.2)", dash="dash"),
        name="Perfect",
    ))
    fig.update_layout(
        height=300, plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=FONT, size=11),
        margin=dict(l=50, r=20, t=30, b=40),
        xaxis=dict(title="Your Confidence %", range=[0, 105], gridcolor=GRID),
        yaxis=dict(title="Actual Outbreak %", range=[0, 105], gridcolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig

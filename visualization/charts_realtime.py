"""
Real-time charts using Plotly:
  1. Planet habitability scores
  2. Star lifecycle curves (L, T, R vs age)
  3. Orbital stability (RL reward over episodes)
  4. Planet evolution over time (all features)
  5. Protoplanetary disk density/temperature profile
  6. Atmospheric composition
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from utils.config import CHART_DIR
from utils.logger import get_logger

log = get_logger("Charts")


# Safe predefined fill colours (proper rgba strings)
FILL_COLORS = [
    "rgba(255,99,71,0.15)",
    "rgba(30,144,255,0.15)",
    "rgba(152,251,152,0.15)",
    "rgba(218,112,214,0.15)",
    "rgba(0,255,136,0.15)",
    "rgba(135,206,235,0.15)",
]

LINE_COLORS = [
    "#ff6347",
    "#1e90ff",
    "#98fb98",
    "#da70d6",
    "#00ff88",
    "#87ceeb",
]


def plot_habitability_dashboard(planets: list, save=True):
    """
    planets: list of dicts with name, habitability_score, eq_temp_K,
             water_fraction, atm_pressure_kPa, orbit_AU, mass_earth
    """
    names  = [p.get("name", f"P{i+1}") for i, p in enumerate(planets)]
    scores = [p.get("habitability_score", 0) for p in planets]
    temps  = [p.get("eq_temp_K", 288)        for p in planets]
    water  = [p.get("water_fraction", 0)      for p in planets]
    masses = [p.get("mass_earth", 1)          for p in planets]

    colors = [
        "#00ff88" if s > 0.6 else "#ffaa00" if s > 0.3 else "#ff4444"
        for s in scores
    ]

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Habitability Scores",
            "Equilibrium Temperature (K)",
            "Water Fraction",
            "Planet Mass (M-Earth)",
            "Hab Score vs Temp",
            "Hab Score vs Water",
        ],
        specs=[
            [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
            [{"type": "bar"}, {"type": "scatter"}, {"type": "scatter"}],
        ],
    )

    fig.add_trace(go.Bar(
        x=names, y=scores, marker_color=colors,
        text=[f"{s:.2f}" for s in scores],
        textposition="auto", name="Habitability"),
        row=1, col=1)

    fig.add_trace(go.Bar(
        x=names, y=temps,
        marker_color=["#ff6b35" if t > 400 else "#4ecdc4" if t < 200 else "#ffe66d"
                      for t in temps],
        name="Eq Temp"),
        row=1, col=2)

    fig.add_trace(go.Bar(
        x=names, y=water, marker_color="#1e90ff", name="Water"),
        row=1, col=3)

    fig.add_trace(go.Bar(
        x=names, y=masses, marker_color="#9b59b6", name="Mass"),
        row=2, col=1)

    fig.add_trace(go.Scatter(
        x=temps, y=scores, mode="markers+text",
        text=names, textposition="top center",
        marker=dict(size=12, color=colors),
        name="Score vs T"),
        row=2, col=2)

    fig.add_trace(go.Scatter(
        x=water, y=scores, mode="markers+text",
        text=names, textposition="top center",
        marker=dict(size=12, color=colors, symbol="diamond"),
        name="Score vs Water"),
        row=2, col=3)

    fig.add_hline(
        y=0.6, line_dash="dash", line_color="green",
        annotation_text="Habitable threshold", row=1, col=1)

    fig.update_layout(
        title="Planet Habitability Dashboard",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        showlegend=False,
        height=700,
    )
    fig.update_xaxes(color="white")
    fig.update_yaxes(color="white")

    if save:
        path = os.path.join(CHART_DIR, "habitability_dashboard.html")
        fig.write_html(path)
        log.info(f"Habitability dashboard saved -> {path}")
    return fig


def plot_star_lifecycle_curves(history: list, star_type="G-type", save=True):
    """Plot L, T, R vs age for a star's lifecycle."""
    ages   = [h["age_yr"] / 1e9   for h in history]
    lums   = [h["luminosity"]      for h in history]
    temps  = [h["temp_K"]          for h in history]
    radii  = [h["radius_solar"]    for h in history]
    stages = [h["stage"]           for h in history]

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=["Luminosity (L-Sun)", "Temperature (K)", "Radius (R-Sun)"])

    for arr, row, color, name in [
        (lums,  1, "#ffd700", "Luminosity"),
        (temps, 2, "#ff6347", "Temperature"),
        (radii, 3, "#00bfff", "Radius"),
    ]:
        fig.add_trace(go.Scatter(
            x=ages, y=arr,
            mode="lines+markers",
            marker=dict(size=6, color=color),
            line=dict(color=color, width=2),
            text=stages,
            hovertemplate="Age: %{x:.2f} Gyr<br>Stage: %{text}<br>Value: %{y:.3f}<extra></extra>",
            name=name,
        ), row=row, col=1)

    seen = set()
    for age, stage in zip(ages, stages):
        if stage not in seen:
            seen.add(stage)
            fig.add_vline(
                x=age, line_dash="dot",
                line_color="rgba(255,255,255,0.3)",
                annotation_text=stage,
                annotation_font_color="white",
                annotation_font_size=9,
            )

    fig.update_layout(
        title=f"{star_type} - Full Lifecycle Curves",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=750,
    )
    fig.update_xaxes(title_text="Age (Gyr)", color="white")
    fig.update_yaxes(color="white")

    if save:
        safe_name = star_type.replace(" ", "_").replace("-", "_")
        path = os.path.join(CHART_DIR, f"lifecycle_{safe_name}.html")
        fig.write_html(path)
        log.info(f"Lifecycle curves saved -> {path}")
    return fig


def plot_planet_evolution(history: list, planet_name="Planet", save=True):
    """Show all planet features evolving over time."""
    keys = [
        "eq_temp_K", "water_fraction", "atm_pressure_kPa",
        "magnetic_field_uT", "habitability_score", "O2_frac",
    ]
    labels = [
        "Eq Temp (K)", "Water Fraction", "Atm Pressure (kPa)",
        "Magnetic Field (uT)", "Habitability Score", "O2 Fraction",
    ]

    ages = [h.get("age_yr", i * 1e6) / 1e6 for i, h in enumerate(history)]

    fig = make_subplots(rows=3, cols=2, subplot_titles=labels)

    for idx, (key, label) in enumerate(zip(keys, labels)):
        row   = idx // 2 + 1
        col   = idx % 2 + 1
        vals  = [h.get(key, 0) for h in history]
        lc    = LINE_COLORS[idx % len(LINE_COLORS)]
        fc    = FILL_COLORS[idx % len(FILL_COLORS)]

        fig.add_trace(go.Scatter(
            x=ages, y=vals,
            mode="lines",
            line=dict(color=lc, width=2),
            name=label,
            fill="tozeroy",
            fillcolor=fc,          # always a valid rgba() string now
        ), row=row, col=col)

    fig.update_layout(
        title=f"{planet_name} - Evolution Over {ages[-1] / 1e3:.0f} Gyr",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=750,
        showlegend=False,
    )
    fig.update_xaxes(title_text="Age (Myr)", color="white")
    fig.update_yaxes(color="white")

    if save:
        safe_name = planet_name.replace(" ", "_")
        path = os.path.join(CHART_DIR, f"planet_evolution_{safe_name}.html")
        fig.write_html(path)
        log.info(f"Planet evolution chart saved -> {path}")
    return fig


def plot_disk_profile(star_mass=1.0, save=True):
    """2D protoplanetary disk surface density and temperature profiles."""
    from core.fluid_dynamics import (disk_surface_density, disk_temperature,
                                      disk_scale_height, sound_speed)

    r     = np.linspace(0.05, 100, 500)
    sigma = disk_surface_density(r)
    temp  = disk_temperature(r)
    cs    = sound_speed(temp)
    H     = disk_scale_height(r, temp, star_mass) / 1.496e11   # convert to AU

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Surface Density (kg/m2)",
            "Temperature (K)",
            "Sound Speed (m/s)",
            "Scale Height (AU)",
        ])

    data_sets = [
        (sigma, 1, 1, "#ffd700"),
        (temp,  1, 2, "#ff6347"),
        (cs,    2, 1, "#98fb98"),
        (H,     2, 2, "#87ceeb"),
    ]
    for arr, row, col, color in data_sets:
        fig.add_trace(go.Scatter(
            x=r, y=arr,
            mode="lines",
            line=dict(color=color, width=2),
        ), row=row, col=col)
        fig.add_vline(
            x=3.0, line_dash="dash", line_color="white",
            annotation_text="Frost Line",
        )

    fig.update_layout(
        title=f"Protoplanetary Disk Profile (M-star = {star_mass:.2f} M-Sun)",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=700,
        showlegend=False,
    )
    fig.update_xaxes(title_text="Radius (AU)", color="white")
    fig.update_yaxes(color="white")

    if save:
        path = os.path.join(CHART_DIR, "disk_profile.html")
        fig.write_html(path)
        log.info(f"Disk profile saved -> {path}")
    return fig


def plot_rl_rewards(rewards: list, save=True):
    """Plot RL orbital optimization rewards over episodes."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(range(len(rewards))), y=rewards,
        mode="lines",
        line=dict(color="#00ff88", width=1.5),
        name="Episode Reward",
    ))

    # Moving average
    w  = min(50, max(1, len(rewards) // 5))
    ma = np.convolve(rewards, np.ones(w) / w, mode="valid")
    fig.add_trace(go.Scatter(
        x=list(range(w - 1, len(rewards))), y=ma,
        mode="lines",
        line=dict(color="#ff6347", width=3),
        name=f"{w}-ep Moving Avg",
    ))

    fig.update_layout(
        title="RL Orbital Optimization - Reward History",
        xaxis_title="Episode",
        yaxis_title="Total Reward",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
    )

    if save:
        path = os.path.join(CHART_DIR, "rl_rewards.html")
        fig.write_html(path)
        log.info(f"RL rewards chart saved -> {path}")
    return fig
"""
Live Dash dashboard that shows EVERYTHING in one browser window:
  - Tab 1: 3D Space Scene (stars, planets, nebula, orbits)
  - Tab 2: Star Birth -> Death Animation (animated 3D)
  - Tab 3: Artificial Planets (3D globes + data)
  - Tab 4: Planet Cross-Sections (2D maps)
  - Tab 5: Star Internal Structure (2D maps)
  - Tab 6: Habitability Dashboard
  - Tab 7: Planet Evolution over time
  - Tab 8: Disk Profile + RL Rewards
  - Tab 9: Habitable Zone Diagram

Opens automatically at http://localhost:8050
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
import webbrowser
import threading
import time
import os
import base64
from utils.config import CHART_DIR, STAR_TYPES, HZ_INNER, HZ_OUTER
from utils.logger import get_logger

log = get_logger("Dashboard")


# ─────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────

STAR_COLORS = {
    "O-type":  "#9bb0ff", "B-type": "#aabfff",
    "A-type":  "#cad7ff", "F-type": "#fff4e8",
    "G-type":  "#ffd700", "K-type": "#ffa500",
    "M-dwarf": "#ff4500",
}


def encode_image(path: str) -> str:
    """Base64-encode a PNG for embedding in Dash."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def orbital_ring(a_AU, e=0.05, inc=5, n=200):
    theta = np.linspace(0, 2 * np.pi, n)
    b = a_AU * np.sqrt(1 - e ** 2)
    x = a_AU * np.cos(theta)
    y = b * np.sin(theta)
    inc_r = np.radians(inc)
    z = y * np.sin(inc_r)
    y = y * np.cos(inc_r)
    return x, y, z


def planet_sphere(cx, cy, cz, r=0.4, color="#1e90ff", n=30):
    """Build a 3D sphere surface trace for a planet."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = cx + r * np.outer(np.cos(u), np.sin(v))
    y = cy + r * np.outer(np.sin(u), np.sin(v))
    z = cz + r * np.outer(np.ones(n), np.cos(v))
    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, color], [1, "white"]],
        showscale=False,
        opacity=0.95,
        name="Planet",
    )


# ─────────────────────────────────────────────────────────────────
#  TAB FIGURES
# ─────────────────────────────────────────────────────────────────

def make_3d_space(planets: list) -> go.Figure:
    """3D scene: nebula + stars + planet spheres + orbits."""
    fig = go.Figure()

    # Nebula cloud
    np.random.seed(7)
    nx = np.random.normal(0, 25, 4000)
    ny = np.random.normal(0, 25, 4000)
    nz = np.random.normal(0, 6,  4000)
    fig.add_trace(go.Scatter3d(
        x=nx, y=ny, z=nz, mode="markers",
        marker=dict(size=1.0, color="rgba(160,80,220,0.12)"),
        name="Nebula", hoverinfo="skip",
    ))

    # Central star (G-type)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0], mode="markers",
        marker=dict(size=30, color="#ffd700",
                    line=dict(width=3, color="white")),
        name="Host Star (G-type)",
        text=["G-type Star<br>M=1.0 M-Sun<br>T=5778 K"],
        hovertemplate="%{text}<extra></extra>",
    ))

    # Planets
    planet_palette = [
        "#1e90ff", "#00cc44", "#ff6347", "#da70d6",
        "#00ced1", "#ffa500", "#ff69b4",
    ]
    for i, p in enumerate(planets):
        orb   = p["orbit_AU"]
        score = p.get("habitability_score", 0)
        angle = np.random.uniform(0, 2 * np.pi)
        px = orb * np.cos(angle)
        py = orb * np.sin(angle)
        pz = np.random.uniform(-0.2, 0.2)

        color = "#00ff88" if score > 0.6 else planet_palette[i % len(planet_palette)]
        size  = max(5, min(20, 5 + p.get("mass_earth", 1) ** 0.3 * 3))

        # Orbit ring
        ox, oy, oz = orbital_ring(orb, e=np.random.uniform(0, 0.12),
                                   inc=np.random.uniform(0, 15))
        fig.add_trace(go.Scatter3d(
            x=ox, y=oy, z=oz, mode="lines",
            line=dict(width=1, color="rgba(200,200,200,0.25)"),
            showlegend=False, hoverinfo="skip",
        ))

        # Planet dot
        label = (f"{p['name']}<br>"
                 f"Orbit: {orb:.2f} AU<br>"
                 f"Mass: {p.get('mass_earth',1):.1f} M-Earth<br>"
                 f"Temp: {p.get('eq_temp_K',288):.0f} K<br>"
                 f"Water: {p.get('water_fraction',0)*100:.0f}%<br>"
                 f"Habitability: {score:.2f}<br>"
                 f"In HZ: {'YES' if p.get('in_habitable_zone') else 'NO'}")

        fig.add_trace(go.Scatter3d(
            x=[px], y=[py], z=[pz], mode="markers+text",
            marker=dict(size=size, color=color,
                        line=dict(width=1.5, color="white"),
                        symbol="circle"),
            text=[p["name"]], textposition="top center",
            textfont=dict(color="white", size=9),
            name=p["name"],
            hovertemplate=label + "<extra></extra>",
        ))

    # Habitable zone ring (green band)
    hz_i = HZ_INNER
    hz_o = HZ_OUTER
    for r, col, nm in [(hz_i, "rgba(0,255,0,0.12)", "HZ Inner"),
                        (hz_o, "rgba(0,255,0,0.06)", "HZ Outer")]:
        theta = np.linspace(0, 2 * np.pi, 200)
        fig.add_trace(go.Scatter3d(
            x=r * np.cos(theta), y=r * np.sin(theta),
            z=np.zeros(200), mode="lines",
            line=dict(color="rgba(0,255,100,0.4)", width=2),
            name=nm, hoverinfo="skip",
        ))

    fig.update_layout(
        title=dict(text="3D Artificial Solar System", font=dict(size=22, color="white")),
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(title="X (AU)", backgroundcolor="black",
                       gridcolor="rgba(255,255,255,0.1)", color="white"),
            yaxis=dict(title="Y (AU)", backgroundcolor="black",
                       gridcolor="rgba(255,255,255,0.1)", color="white"),
            zaxis=dict(title="Z (AU)", backgroundcolor="black",
                       gridcolor="rgba(255,255,255,0.1)", color="white"),
            bgcolor="black",
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(0,0,0,0.6)", font=dict(color="white", size=9)),
        margin=dict(l=0, r=0, t=50, b=0),
        height=700,
    )
    return fig


def make_star_lifecycle_animation(lifecycles: dict) -> go.Figure:
    """
    Animated 3D HR-diagram showing star birth -> death.
    Each frame = one lifecycle snapshot.
    """
    all_frames = []
    colors_map = {
        "Nebula": "gray", "Protostar": "sienna",
        "Pre-Main-Sequence": "orange", "Main Sequence": "yellow",
        "Subgiant": "goldenrod", "Red Giant": "red",
        "Red Supergiant": "darkred", "AGB": "orangered",
        "Planetary Nebula": "violet", "Supernova": "white",
        "Hypernova": "cyan", "White Dwarf": "lightblue",
        "Neutron Star": "deepskyblue", "Black Hole": "dimgray",
    }

    stype_symbols = {"G-type": "circle", "B-type": "diamond", "M-dwarf": "square"}

    # Build combined trace data per star type
    traces_init = []
    all_frames_data = {st: [] for st in lifecycles}

    for stype, hist in lifecycles.items():
        symbol = stype_symbols.get(stype, "circle")
        color  = STAR_COLORS.get(stype, "white")
        lums   = [max(h["luminosity"], 1e-5)   for h in hist]
        temps  = [max(h["temp_K"], 1)           for h in hist]
        radii  = [max(h["radius_solar"], 1e-4)  for h in hist]
        stages = [h["stage"]                    for h in hist]
        ages   = [h["age_yr"] / 1e9             for h in hist]

        for i, (l, t, r, s, a) in enumerate(zip(lums, temps, radii, stages, ages)):
            all_frames_data[stype].append({
                "log_T": np.log10(t),
                "log_L": np.log10(l),
                "log_R": np.log10(r),
                "stage": s, "age": a,
                "color": colors_map.get(s, color),
            })

    # Full path traces
    for stype, hist in lifecycles.items():
        lums  = [np.log10(max(h["luminosity"], 1e-5)) for h in hist]
        temps = [np.log10(max(h["temp_K"], 1))         for h in hist]
        radii = [np.log10(max(h["radius_solar"], 1e-4)) for h in hist]
        stgs  = [h["stage"]                             for h in hist]
        ages  = [h["age_yr"] / 1e9                      for h in hist]
        stg_colors = [colors_map.get(s, "white") for s in stgs]

        traces_init.append(go.Scatter3d(
            x=temps, y=lums, z=radii,
            mode="lines+markers",
            line=dict(color="rgba(255,255,255,0.3)", width=2),
            marker=dict(size=7, color=stg_colors,
                        line=dict(width=1, color="white")),
            text=[f"{stype}<br>Stage: {s}<br>Age: {a:.3f} Gyr"
                  for s, a in zip(stgs, ages)],
            hovertemplate="%{text}<extra></extra>",
            name=stype,
        ))

    fig = go.Figure(data=traces_init)

    # Animated current-position marker (slider frames)
    max_frames = max(len(h) for h in lifecycles.values())
    frames = []
    for fi in range(max_frames):
        frame_traces = list(traces_init)   # keep path lines
        for stype, hist in lifecycles.items():
            idx = min(fi, len(hist) - 1)
            h   = hist[idx]
            lt  = np.log10(max(h["temp_K"], 1))
            ll  = np.log10(max(h["luminosity"], 1e-5))
            lr  = np.log10(max(h["radius_solar"], 1e-4))
            stage = h["stage"]
            col   = colors_map.get(stage, "white")
            sz    = 25 if stage in ["Supernova","Hypernova","Red Giant","Red Supergiant"] else 14

            frame_traces.append(go.Scatter3d(
                x=[lt], y=[ll], z=[lr],
                mode="markers+text",
                marker=dict(size=sz, color=col,
                            line=dict(width=2, color="white"),
                            symbol="circle"),
                text=[f"{stype}: {stage}"],
                textposition="top center",
                textfont=dict(color="white", size=10),
                showlegend=False,
                hovertemplate=f"{stype}<br>Stage: {stage}<br>"
                              f"Age: {h['age_yr']/1e9:.3f} Gyr<br>"
                              f"T={h['temp_K']:.0f} K<br>"
                              f"L={h['luminosity']:.3f} L-Sun<br>"
                              f"R={h['radius_solar']:.3f} R-Sun"
                              "<extra></extra>",
                name=f"{stype} current",
            ))
        frames.append(go.Frame(data=frame_traces, name=str(fi)))

    fig.frames = frames

    fig.update_layout(
        title=dict(text="Star Birth to Death - Animated 3D HR Diagram",
                   font=dict(size=20, color="white")),
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(title="log Temperature (K)", autorange="reversed",
                       color="white", gridcolor="rgba(255,255,255,0.15)",
                       backgroundcolor="black"),
            yaxis=dict(title="log Luminosity (L-Sun)",
                       color="white", gridcolor="rgba(255,255,255,0.15)",
                       backgroundcolor="black"),
            zaxis=dict(title="log Radius (R-Sun)",
                       color="white", gridcolor="rgba(255,255,255,0.15)",
                       backgroundcolor="black"),
            bgcolor="black",
        ),
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(0,0,0,0.6)"),
        margin=dict(l=0, r=0, t=60, b=0),
        height=700,
        updatemenus=[dict(
            type="buttons", showactive=False,
            y=1.05, x=0.5, xanchor="center",
            buttons=[
                dict(label="Play Birth->Death",
                     method="animate",
                     args=[None, {"frame": {"duration": 400, "redraw": True},
                                  "fromcurrent": True,
                                  "transition": {"duration": 200}}]),
                dict(label="Pause",
                     method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                    "transition": {"duration": 0}}]),
            ],
        )],
        sliders=[dict(
            steps=[dict(method="animate",
                        args=[[str(k)], {"mode": "immediate",
                                         "frame": {"duration": 300, "redraw": True},
                                         "transition": {"duration": 100}}],
                        label=str(k)) for k in range(len(frames))],
            active=0,
            y=0, x=0, xanchor="left",
            len=1.0,
            currentvalue=dict(prefix="Frame: ", font=dict(color="white")),
            font=dict(color="white"),
        )],
    )
    return fig


def make_planet_globes(planets: list) -> go.Figure:
    """Render each artificial planet as a 3D sphere with labels."""
    n     = len(planets)
    cols  = min(n, 3)
    rows  = (n + cols - 1) // cols

    fig = make_subplots(
        rows=rows, cols=cols,
        specs=[[{"type": "surface"} for _ in range(cols)] for _ in range(rows)],
        subplot_titles=[p["name"] for p in planets],
    )

    planet_base_colors = [
        ["#1e3a5f", "#1e90ff", "#00ff88"],   # ocean world
        ["#8b4513", "#cd853f", "#f4a460"],   # rocky desert
        ["#006400", "#228b22", "#7fff00"],   # forest/jungle
        ["#4b0082", "#8a2be2", "#da70d6"],   # exotic
        ["#8b0000", "#dc143c", "#ff6347"],   # hot rocky
    ]

    for i, p in enumerate(planets):
        r   = i // cols + 1
        c   = i % cols  + 1
        u   = np.linspace(0, 2 * np.pi, 60)
        v   = np.linspace(0, np.pi, 60)

        # Surface colour based on water fraction
        water = p.get("water_fraction", 0)
        score = p.get("habitability_score", 0)

        if water > 0.4:
            cs = [[0, "#003366"], [0.4, "#1e90ff"], [0.6, "#00aa44"],
                  [0.8, "#228b22"], [1.0, "#f5deb3"]]
        elif water > 0.1:
            cs = [[0, "#8b4513"], [0.3, "#1e90ff"], [0.6, "#228b22"],
                  [0.9, "#f5deb3"], [1.0, "#fffacd"]]
        elif score < 0.2:
            cs = [[0, "#8b0000"], [0.5, "#dc143c"], [1.0, "#ff6347"]]
        else:
            cs = [[0, "#4b0082"], [0.5, "#8a2be2"], [1.0, "#da70d6"]]

        # Generate surface with terrain noise
        noise = np.random.rand(60, 60) * 0.08 - 0.04
        R_base = 1.0
        Rx = (R_base + noise) * np.outer(np.cos(u), np.sin(v))
        Ry = (R_base + noise) * np.outer(np.sin(u), np.sin(v))
        Rz = (R_base + noise) * np.outer(np.ones(60), np.cos(v))

        # Color map value (simulate continents + ocean)
        color_val = (np.sin(3 * np.outer(u, np.ones(60))) *
                     np.cos(2 * np.outer(np.ones(60), v)) + 1) / 2

        hab_label = ("HABITABLE" if score > 0.6
                     else "MARGINAL" if score > 0.3 else "UNINHABITABLE")

        fig.add_trace(go.Surface(
            x=Rx, y=Ry, z=Rz,
            surfacecolor=color_val,
            colorscale=cs,
            showscale=False,
            opacity=1.0,
            name=p["name"],
            hovertemplate=(
                f"<b>{p['name']}</b><br>"
                f"Status: {hab_label}<br>"
                f"Orbit: {p['orbit_AU']:.3f} AU<br>"
                f"Mass: {p.get('mass_earth',1):.2f} M-Earth<br>"
                f"Radius: {p.get('radius_earth',1):.2f} R-Earth<br>"
                f"Temp: {p.get('eq_temp_K',288):.1f} K<br>"
                f"Water: {water*100:.0f}%<br>"
                f"O2: {p.get('O2_frac',0)*100:.1f}%<br>"
                f"Atm: {p.get('atm_pressure_kPa',0):.0f} kPa<br>"
                f"Mag field: {p.get('magnetic_field_uT',0):.0f} uT<br>"
                f"In HZ: {'YES' if p.get('in_habitable_zone') else 'NO'}<br>"
                f"Habitability: {score:.2f}/1.0"
                "<extra></extra>"
            ),
        ), row=r, col=c)

        # Atmosphere halo
        atm_r = 1.12
        Ax = atm_r * np.outer(np.cos(u), np.sin(v))
        Ay = atm_r * np.outer(np.sin(u), np.sin(v))
        Az = atm_r * np.outer(np.ones(60), np.cos(v))
        atm_color = ("rgba(0,200,100,0.08)" if score > 0.6
                     else "rgba(200,200,0,0.05)")
        fig.add_trace(go.Surface(
            x=Ax, y=Ay, z=Az,
            colorscale=[[0, atm_color], [1, atm_color]],
            showscale=False, opacity=0.15,
            hoverinfo="skip", name=f"{p['name']} atmosphere",
        ), row=r, col=c)

    fig.update_layout(
        title=dict(text="Artificial Planets - 3D Globe View",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#050510",
        font=dict(color="white"),
        height=max(400, rows * 400),
        margin=dict(l=0, r=0, t=60, b=0),
    )

    for i in range(1, rows * cols + 1):
        for ax in [f"scene{i}" if i > 1 else "scene"]:
            fig.update_layout(**{ax: dict(
                bgcolor="#050510",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
            )})

    return fig


def make_habitability_chart(planets: list) -> go.Figure:
    """Detailed habitability dashboard."""
    names  = [p.get("name", f"P{i+1}") for i, p in enumerate(planets)]
    scores = [p.get("habitability_score", 0)   for p in planets]
    temps  = [p.get("eq_temp_K", 288)           for p in planets]
    water  = [p.get("water_fraction", 0)         for p in planets]
    masses = [p.get("mass_earth", 1)             for p in planets]
    o2     = [p.get("O2_frac", 0) * 100          for p in planets]
    mag    = [p.get("magnetic_field_uT", 0)      for p in planets]
    hz     = [p.get("in_habitable_zone", 0)      for p in planets]

    bar_colors = ["#00ff88" if s > 0.6 else "#ffaa00" if s > 0.3
                  else "#ff4444" for s in scores]

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            "Habitability Score", "Equilibrium Temperature (K)",
            "Water Coverage %", "Planet Mass (M-Earth)",
            "O2 Fraction %", "Magnetic Field (uT)",
            "Score vs Temperature", "Score vs Water",
            "In Habitable Zone",
        ],
    )

    datasets = [
        (scores, 1, 1, bar_colors, "Score"),
        (temps,  1, 2, "#ff9966",  "Temp K"),
        ([w * 100 for w in water], 1, 3, "#1e90ff", "Water %"),
        (masses, 2, 1, "#9b59b6",  "Mass"),
        (o2,     2, 2, "#00ddaa",  "O2 %"),
        (mag,    2, 3, "#ff69b4",  "Mag uT"),
    ]

    for vals, row, col, color, nm in datasets:
        fig.add_trace(go.Bar(
            x=names, y=vals,
            marker_color=color if isinstance(color, list)
                          else [color] * len(names),
            text=[f"{v:.2f}" for v in vals],
            textposition="auto", name=nm,
        ), row=row, col=col)

    fig.add_trace(go.Scatter(
        x=temps, y=scores, mode="markers+text", text=names,
        textposition="top center",
        marker=dict(size=14, color=bar_colors,
                    line=dict(width=1, color="white")),
        name="Score vs T",
    ), row=3, col=1)

    fig.add_trace(go.Scatter(
        x=[w * 100 for w in water], y=scores,
        mode="markers+text", text=names,
        textposition="top center",
        marker=dict(size=14, color=bar_colors, symbol="diamond",
                    line=dict(width=1, color="white")),
        name="Score vs Water",
    ), row=3, col=2)

    fig.add_trace(go.Bar(
        x=names, y=hz,
        marker_color=["#00ff88" if h else "#ff4444" for h in hz],
        text=["IN HZ" if h else "Out HZ" for h in hz],
        textposition="auto", name="In HZ",
    ), row=3, col=3)

    fig.add_hline(y=0.6, line_dash="dash", line_color="#00ff88",
                  annotation_text="Habitable", row=1, col=1)
    fig.add_hline(y=273, line_dash="dot", line_color="cyan",
                  annotation_text="0C",  row=1, col=2)
    fig.add_hline(y=373, line_dash="dot", line_color="orange",
                  annotation_text="100C", row=1, col=2)

    fig.update_layout(
        title=dict(text="Planet Habitability Analysis Dashboard",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        showlegend=False,
        height=850,
    )
    fig.update_xaxes(color="white", tickfont=dict(size=8))
    fig.update_yaxes(color="white")
    return fig


def make_evolution_chart(evolutions: list) -> go.Figure:
    """Planet evolution over time — multi-feature animated chart."""
    if not evolutions:
        return go.Figure()

    keys = ["eq_temp_K", "water_fraction", "atm_pressure_kPa",
            "magnetic_field_uT", "habitability_score", "O2_frac"]
    labels = ["Eq Temp (K)", "Water Fraction", "Atm Pressure (kPa)",
               "Magnetic Field (uT)", "Habitability Score", "O2 Fraction"]
    line_colors = ["#ff6347", "#1e90ff", "#98fb98",
                    "#da70d6", "#00ff88", "#87ceeb"]
    fill_colors = ["rgba(255,99,71,0.15)", "rgba(30,144,255,0.15)",
                    "rgba(152,251,152,0.15)", "rgba(218,112,214,0.15)",
                    "rgba(0,255,136,0.15)", "rgba(135,206,235,0.15)"]

    fig = make_subplots(rows=3, cols=2, subplot_titles=labels)

    for ename, hist in evolutions:
        ages = [h.get("age_yr", i * 5e5) / 1e6 for i, h in enumerate(hist)]
        for idx, (key, label) in enumerate(zip(keys, labels)):
            row = idx // 2 + 1
            col = idx % 2  + 1
            vals = [h.get(key, 0) for h in hist]
            fig.add_trace(go.Scatter(
                x=ages, y=vals, mode="lines",
                line=dict(color=line_colors[idx], width=2),
                fill="tozeroy", fillcolor=fill_colors[idx],
                name=f"{ename} - {label}",
            ), row=row, col=col)

    fig.update_layout(
        title=dict(text="Planet Evolution Over Millions of Years",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=800, showlegend=False,
    )
    fig.update_xaxes(title_text="Age (Myr)", color="white")
    fig.update_yaxes(color="white")
    return fig


def make_disk_chart() -> go.Figure:
    """Protoplanetary disk profiles."""
    from core.fluid_dynamics import (disk_surface_density, disk_temperature,
                                      disk_scale_height, sound_speed)

    r     = np.linspace(0.05, 50, 500)
    sigma = disk_surface_density(r)
    temp  = disk_temperature(r)
    cs    = sound_speed(temp)
    H     = disk_scale_height(r, temp, 1.0) / 1.496e11

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Surface Density (kg/m2)",
            "Temperature (K)",
            "Sound Speed (m/s)",
            "Scale Height (AU)",
        ]
    )

    # Pre-defined safe fill + line colors — NO string manipulation
    chart_styles = [
        (sigma, 1, 1, "#ffd700", "rgba(255,215,0,0.12)"),
        (temp,  1, 2, "#ff6347", "rgba(255,99,71,0.12)"),
        (cs,    2, 1, "#98fb98", "rgba(152,251,152,0.12)"),
        (H,     2, 2, "#87ceeb", "rgba(135,206,235,0.12)"),
    ]

    for arr, row, col, line_color, fill_color in chart_styles:
        fig.add_trace(go.Scatter(
            x=r, y=arr,
            mode="lines",
            line=dict(color=line_color, width=2.5),
            fill="tozeroy",
            fillcolor=fill_color,
        ), row=row, col=col)

        fig.add_vline(
            x=3.0,
            line_dash="dash",
            line_color="rgba(255,255,255,0.5)",
            annotation_text="Frost Line (3 AU)",
            annotation_font_color="white",
        )

    fig.update_layout(
        title=dict(
            text="Protoplanetary Disk - Formation Profiles",
            font=dict(size=20, color="white")
        ),
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=650,
        showlegend=False,
    )
    fig.update_xaxes(title_text="Radius (AU)", color="white",
                     gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(color="white", gridcolor="rgba(255,255,255,0.1)")
    return fig

def make_rl_chart(rewards: list) -> go.Figure:
    """RL orbital optimization reward history."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(rewards))), y=rewards,
        mode="lines",
        line=dict(color="rgba(0,255,136,0.5)", width=1),
        name="Episode Reward", fill="tozeroy",
        fillcolor="rgba(0,255,136,0.08)",
    ))
    w  = min(50, max(1, len(rewards) // 5))
    ma = np.convolve(rewards, np.ones(w) / w, mode="valid")
    fig.add_trace(go.Scatter(
        x=list(range(w - 1, len(rewards))), y=ma,
        mode="lines", line=dict(color="#ff6347", width=3),
        name=f"{w}-ep Moving Average",
    ))
    fig.add_hline(y=0, line_dash="dash",
                  line_color="rgba(255,255,255,0.3)")
    fig.update_layout(
        title=dict(text="RL Orbital Stability Optimization",
                   font=dict(size=20, color="white")),
        xaxis_title="Episode", yaxis_title="Total Reward",
        paper_bgcolor="#0a0a1a", plot_bgcolor="#0d0d2b",
        font=dict(color="white"), height=500,
        legend=dict(bgcolor="rgba(0,0,0,0.5)"),
    )
    return fig


def make_hz_diagram() -> go.Figure:
    """Habitable zone comparison across star types."""
    fig = go.Figure()
    stypes = list(STAR_TYPES.keys())
    for i, stype in enumerate(stypes):
        info = STAR_TYPES[stype]
        lum  = np.mean(info["mass_range"]) ** 4
        hz_i = HZ_INNER * lum ** 0.5
        hz_o = HZ_OUTER * lum ** 0.5
        col  = STAR_COLORS.get(stype, "white")
        temp_mid = np.mean(info["temp_range"])

        # HZ band
        fig.add_trace(go.Bar(
            x=[hz_o - hz_i], y=[stype],
            base=[hz_i], orientation="h",
            marker_color="rgba(0,255,100,0.35)",
            marker_line_color="rgba(0,255,100,0.8)",
            marker_line_width=1.5,
            name="HZ" if i == 0 else None,
            showlegend=i == 0,
            hovertemplate=f"{stype}<br>HZ: {hz_i:.2f} - {hz_o:.2f} AU<extra></extra>",
        ))

        # Star marker
        fig.add_trace(go.Scatter(
            x=[0.005 * lum ** 0.5], y=[stype],
            mode="markers",
            marker=dict(size=18, color=col, symbol="star",
                        line=dict(width=1, color="white")),
            name=stype,
            hovertemplate=f"{stype}<br>T={temp_mid:.0f}K<br>L={lum:.3f}L-Sun<extra></extra>",
        ))

    # Reference bodies
    for body, au, col in [("Earth", 1.0, "cyan"),
                            ("Venus", 0.72, "orange"),
                            ("Mars",  1.52, "red")]:
        fig.add_vline(x=au, line_dash="dash", line_color=col,
                      annotation_text=body,
                      annotation_font_color=col)

    fig.update_layout(
        title=dict(text="Habitable Zones Across Star Types",
                   font=dict(size=20, color="white")),
        xaxis=dict(title="Orbital Distance (AU)", type="log",
                   color="white", gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(color="white"),
        paper_bgcolor="#0a0a1a", plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=550,
        legend=dict(bgcolor="rgba(0,0,0,0.5)", font=dict(color="white")),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
#  DASH APP
# ─────────────────────────────────────────────────────────────────

def launch_dashboard(planets: list, lifecycles: dict,
                     evolutions: list, rewards: list):
    """Build and launch the full Dash dashboard."""

    app = dash.Dash(__name__, suppress_callback_exceptions=True)

    tab_style = {
        "backgroundColor": "#0d0d2b",
        "color": "#aaaacc",
        "border": "1px solid #333",
        "padding": "8px 16px",
        "fontWeight": "bold",
    }
    tab_selected = {
        "backgroundColor": "#1a1a3e",
        "color": "#00ff88",
        "border": "1px solid #00ff88",
        "borderBottom": "none",
        "padding": "8px 16px",
        "fontWeight": "bold",
    }

    app.layout = html.Div(
        style={"backgroundColor": "#050510", "fontFamily": "Arial, sans-serif",
               "minHeight": "100vh", "padding": "0 0 40px 0"},
        children=[

            # Header
            html.Div(style={
                "background": "linear-gradient(135deg,#0a0a2a,#1a0a3a)",
                "padding": "30px", "textAlign": "center",
                "borderBottom": "2px solid #00ff88",
            }, children=[
                html.H1("ARTIFICIAL PLANETS SIMULATION",
                        style={"color": "#00ff88", "fontSize": "2.2rem",
                               "margin": "0", "letterSpacing": "4px"}),
                html.P("Physics-Informed ML | VAE | Diffusion | Neural ODE | RL | TGN",
                       style={"color": "#aaaacc", "margin": "8px 0 0 0",
                              "fontSize": "0.95rem"}),
            ]),

            # Stats row
            html.Div(style={
                "display": "flex", "justifyContent": "center",
                "gap": "20px", "padding": "20px",
                "flexWrap": "wrap",
            }, children=[
                _stat_card("Planets Generated", str(len(planets)), "#00ff88"),
                _stat_card("Star Types Simulated", str(len(lifecycles)), "#ffd700"),
                _stat_card("Most Habitable",
                           max(planets, key=lambda x: x["habitability_score"])["name"],
                           "#1e90ff"),
                _stat_card("Best Habitability Score",
                           f"{max(p['habitability_score'] for p in planets):.2f}/1.0",
                           "#ff69b4"),
            ]),

            # Tabs
            dcc.Tabs(
                style={"backgroundColor": "#0a0a1a"},
                children=[

                    dcc.Tab(label="3D Space Scene", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("Interactive 3D view — drag to rotate, scroll to zoom, hover planets for info.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        dcc.Graph(figure=make_3d_space(planets),
                                  style={"height":"700px"}),
                    ]),

                    dcc.Tab(label="Star Birth -> Death", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("Press 'Play' to animate the full stellar lifecycle. "
                               "Use the slider to scrub through stages.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        dcc.Graph(figure=make_star_lifecycle_animation(lifecycles),
                                  style={"height":"750px"}),
                    ]),

                    dcc.Tab(label="Artificial Planets", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("3D rendered artificial planets generated by VAE + Diffusion Model. "
                               "Hover each globe for full data.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        dcc.Graph(figure=make_planet_globes(planets),
                                  style={"height": f"{max(400, ((len(planets)+2)//3)*420)}px"}),
                    ]),

                    dcc.Tab(label="Planet Maps (2D)", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("2D cross-section maps of each planet — click to enlarge.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        html.Div(style={
                            "display":"flex","flexWrap":"wrap","gap":"16px",
                            "padding":"16px","justifyContent":"center",
                        }, children=[
                            html.Div(style={
                                "border":"1px solid #333","borderRadius":"8px",
                                "overflow":"hidden","backgroundColor":"#0a0a1a",
                                "maxWidth":"520px",
                            }, children=[
                                html.P(p["name"],
                                       style={"color":"#00ff88","textAlign":"center",
                                              "margin":"8px","fontWeight":"bold"}),
                                html.Img(
                                    src=encode_image(os.path.join(
                                        CHART_DIR,
                                        f"planet_map_{p['name'].replace(' ','_')}.png")),
                                    style={"width":"100%","display":"block"},
                                ),
                            ]) for p in planets
                        ]),
                    ]),

                    dcc.Tab(label="Star Structure (2D)", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("Internal structure diagrams for each simulated star type.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        html.Div(style={
                            "display":"flex","flexWrap":"wrap","gap":"16px",
                            "padding":"16px","justifyContent":"center",
                        }, children=[
                            html.Div(style={
                                "border":"1px solid #333","borderRadius":"8px",
                                "overflow":"hidden","backgroundColor":"#0a0a1a",
                            }, children=[
                                html.P(stype,
                                       style={"color":"#ffd700","textAlign":"center",
                                              "margin":"8px","fontWeight":"bold"}),
                                html.Img(
                                    src=encode_image(os.path.join(
                                        CHART_DIR,
                                        f"star_structure_{stype.replace(' ','_').replace('-','_')}.png")),
                                    style={"width":"100%","display":"block"},
                                ),
                            ]) for stype in lifecycles
                        ]),
                    ]),

                    dcc.Tab(label="Habitability Analysis", style=tab_style,
                            selected_style=tab_selected, children=[
                        dcc.Graph(figure=make_habitability_chart(planets),
                                  style={"height":"870px"}),
                    ]),

                    dcc.Tab(label="Planet Evolution", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("How each planet's properties change over millions of years.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        dcc.Graph(figure=make_evolution_chart(evolutions),
                                  style={"height":"820px"}),
                    ]),

                    dcc.Tab(label="Disk + RL Rewards", style=tab_style,
                            selected_style=tab_selected, children=[
                        dcc.Graph(figure=make_disk_chart(),
                                  style={"height":"650px"}),
                        dcc.Graph(figure=make_rl_chart(rewards),
                                  style={"height":"500px"}),
                    ]),

                    dcc.Tab(label="Habitable Zones", style=tab_style,
                            selected_style=tab_selected, children=[
                        html.P("Habitable zone widths across all star types with reference planets.",
                               style={"color":"#aaa","padding":"10px 20px","margin":"0"}),
                        dcc.Graph(figure=make_hz_diagram(),
                                  style={"height":"580px"}),
                        html.Img(
                            src=encode_image(os.path.join(
                                CHART_DIR, "habitable_zone_diagram.png")),
                            style={"width":"90%","margin":"0 auto",
                                   "display":"block"},
                        ),
                    ]),
                ]
            ),
        ]
    )

    def open_browser():
        time.sleep(1.5)
        webbrowser.open("http://localhost:8050")

    threading.Thread(target=open_browser, daemon=True).start()
    log.info("Dashboard launching at http://localhost:8050 ...")
    app.run(debug=False, port=8050)


def _stat_card(label, value, color):
    return html.Div(style={
        "backgroundColor": "#0d0d2b",
        "border": f"1px solid {color}",
        "borderRadius": "10px",
        "padding": "16px 28px",
        "textAlign": "center",
        "minWidth": "180px",
    }, children=[
        html.P(label, style={"color": "#aaaacc", "margin": "0",
                              "fontSize": "0.8rem"}),
        html.H3(value, style={"color": color, "margin": "6px 0 0 0",
                               "fontSize": "1.4rem"}),
    ])
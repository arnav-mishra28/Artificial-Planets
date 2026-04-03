"""
3D Interactive Space Scene:
  - Stars with correct colours (O=blue → M=red)
  - Planets with orbital ellipses
  - Nebula particle clouds
  - Supernova shockwave animation
All rendered with Plotly 3D scatter + surface.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from utils.config import CHART_DIR, AU
from utils.logger import get_logger

log = get_logger("Space3D")

STAR_COLORS = {
    "O-type": "#9bb0ff", "B-type": "#aabfff",
    "A-type": "#cad7ff", "F-type": "#f8f7ff",
    "G-type": "#fff4e8", "K-type": "#ffd2a1",
    "M-dwarf": "#ffcc6f",
}

STAR_SIZES = {
    "O-type": 50, "B-type": 40, "A-type": 30,
    "F-type": 25, "G-type": 20, "K-type": 18, "M-dwarf": 15,
}


def make_orbital_ellipse(a_AU: float, e=0.05, inc_deg=5.0, n=200):
    """Generate 3D orbital ellipse points."""
    theta = np.linspace(0, 2*np.pi, n)
    b     = a_AU * np.sqrt(1 - e**2)
    x     = a_AU * np.cos(theta)
    y     = b   * np.sin(theta)
    # Apply inclination
    inc   = np.radians(inc_deg)
    z     = y * np.sin(inc)
    y     = y * np.cos(inc)
    return x, y, z


def make_nebula_cloud(center=(0,0,0), n_particles=2000, radius=5):
    """Generate a nebula as a Gaussian particle cloud."""
    cx, cy, cz = center
    x = np.random.normal(cx, radius, n_particles)
    y = np.random.normal(cy, radius, n_particles)
    z = np.random.normal(cz, radius * 0.3, n_particles)
    return x, y, z


def render_star_system(star_data: list, planet_data: list,
                        show_nebula=True, save=True):
    """
    Render a full 3D star system.
    star_data: list of dicts with {x,y,z, type, mass_solar, luminosity, temp_K}
    planet_data: list of dicts with {star_idx, orbit_AU, mass_earth, habitability_score, name}
    """
    fig = go.Figure()

    # ── Nebula ────────────────────────────────────────────────────
    if show_nebula:
        nx, ny, nz = make_nebula_cloud(n_particles=3000, radius=20)
        fig.add_trace(go.Scatter3d(
            x=nx, y=ny, z=nz,
            mode="markers",
            marker=dict(size=1.2, color="rgba(150,80,200,0.15)"),
            name="Nebula",
            hovertemplate="Nebula particle<extra></extra>",
        ))

    # ── Stars ─────────────────────────────────────────────────────
    for i, s in enumerate(star_data):
        stype = s.get("type", "G-type")
        color = STAR_COLORS.get(stype, "#ffffff")
        size  = STAR_SIZES.get(stype, 20)
        fig.add_trace(go.Scatter3d(
            x=[s["x"]], y=[s["y"]], z=[s["z"]],
            mode="markers+text",
            marker=dict(size=size, color=color,
                        symbol="circle",
                        line=dict(width=2, color="white")),
            text=[f"⭐ {stype}<br>M={s['mass_solar']:.2f}M☉<br>"
                  f"T={s['temp_K']:.0f}K<br>L={s['luminosity']:.2f}L☉"],
            textposition="top center",
            name=f"Star {i+1} ({stype})",
        ))

    # ── Planets + Orbits ──────────────────────────────────────────
    planet_colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b"]
    for j, p in enumerate(planet_data):
        s_idx = p.get("star_idx", 0)
        sx, sy, sz = star_data[s_idx]["x"], star_data[s_idx]["y"], star_data[s_idx]["z"]
        orb   = p["orbit_AU"]
        score = p.get("habitability_score", 0)
        px, py, pz = make_orbital_ellipse(orb, e=np.random.uniform(0,0.15))

        # Orbital path
        fig.add_trace(go.Scatter3d(
            x=sx+px, y=sy+py, z=sz+pz,
            mode="lines",
            line=dict(width=1.5, color="rgba(200,200,200,0.3)"),
            name=f"Orbit {j+1}",
            showlegend=False,
        ))

        # Planet marker (size ∝ mass)
        angle  = np.random.uniform(0, 2*np.pi)
        plx = sx + orb * np.cos(angle)
        ply = sy + orb * np.sin(angle)
        plz = sz + np.random.uniform(-0.1, 0.1)
        pcolor = planet_colors[j % len(planet_colors)]
        if score > 0.6:
            pcolor = "#00ff88"    # habitable → green glow

        fig.add_trace(go.Scatter3d(
            x=[plx], y=[ply], z=[plz],
            mode="markers+text",
            marker=dict(size=8 + p.get("mass_earth",1)**0.3,
                        color=pcolor,
                        symbol="circle",
                        line=dict(width=1, color="white")),
            text=[f"🪐 {p.get('name','P'+str(j+1))}<br>"
                  f"Orbit={orb:.2f}AU<br>"
                  f"Mass={p.get('mass_earth',1):.1f}M⊕<br>"
                  f"Hab={score:.2f}"],
            textposition="top center",
            name=f"Planet {j+1}",
        ))

    fig.update_layout(
        title=dict(text="🌌 Artificial Solar System — 3D View",
                   font=dict(size=20, color="white")),
        paper_bgcolor="black",
        plot_bgcolor="black",
        scene=dict(
            xaxis=dict(title="X (AU)", backgroundcolor="black",
                       gridcolor="gray", color="white"),
            yaxis=dict(title="Y (AU)", backgroundcolor="black",
                       gridcolor="gray", color="white"),
            zaxis=dict(title="Z (AU)", backgroundcolor="black",
                       gridcolor="gray", color="white"),
            bgcolor="black",
        ),
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(0,0,0,0.5)", font=dict(color="white")),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    if save:
        path = os.path.join(CHART_DIR, "space_3d.html")
        fig.write_html(path)
        log.info(f"3D space chart → {path}")
    return fig


def render_star_lifecycle_3d(history: list, star_type="G-type", save=True):
    """
    3D chart of star lifecycle: luminosity vs temperature vs radius.
    """
    lums   = [h["luminosity"]   for h in history]
    temps  = [h["temp_K"]       for h in history]
    radii  = [h["radius_solar"] for h in history]
    stages = [h["stage"]        for h in history]
    ages   = [h["age_yr"]/1e9   for h in history]

    stage_colors = {
        "Nebula":"gray", "Protostar":"brown", "Pre-Main-Sequence":"orange",
        "Main Sequence":"yellow", "Subgiant":"goldenrod", "Red Giant":"red",
        "Red Supergiant":"darkred", "AGB":"orangered",
        "Planetary Nebula":"violet", "Supernova":"white", "Hypernova":"cyan",
        "White Dwarf":"lightblue", "Neutron Star":"deepskyblue",
        "Black Hole":"black", "Horizontal Branch":"green",
    }

    colors = [stage_colors.get(s, "white") for s in stages]

    fig = go.Figure(data=[go.Scatter3d(
        x=np.log10(np.array(temps)+1),
        y=np.log10(np.array(lums)+1e-5),
        z=np.log10(np.array(radii)+1e-4),
        mode="markers+lines",
        marker=dict(size=8, color=colors, symbol="circle",
                    line=dict(width=1, color="white")),
        line=dict(color="rgba(255,255,255,0.4)", width=2),
        text=[f"Stage: {s}<br>Age: {a:.2f} Gyr<br>"
              f"T: {t:.0f}K  L: {l:.2f}L☉  R: {r:.2f}R☉"
              for s,a,t,l,r in zip(stages, ages, temps, lums, radii)],
        hovertemplate="%{text}<extra></extra>",
        name="Stellar Evolution",
    )])

    fig.update_layout(
        title=f"⭐ {star_type} Lifecycle — 3D HR-Evolution Diagram",
        paper_bgcolor="black",
        scene=dict(
            xaxis_title="log T (K)",
            yaxis_title="log L (L☉)",
            zaxis_title="log R (R☉)",
            bgcolor="black",
            xaxis=dict(color="white", gridcolor="gray"),
            yaxis=dict(color="white", gridcolor="gray"),
            zaxis=dict(color="white", gridcolor="gray"),
        ),
        font=dict(color="white"),
        margin=dict(l=0,r=0,t=50,b=0),
    )

    if save:
        path = os.path.join(CHART_DIR, f"star_lifecycle_3d_{star_type.replace(' ','_')}.html")
        fig.write_html(path)
        log.info(f"Star lifecycle 3D → {path}")
    return fig
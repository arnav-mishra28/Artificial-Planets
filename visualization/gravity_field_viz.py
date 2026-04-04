"""
Gravity field and orbital heat map visualizations.
- 2D gravity potential field
- 3D gravity well surface
- Temperature distribution map across disk
- Orbital velocity field
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from utils.config import G, M_SUN, AU, CHART_DIR
from utils.logger import get_logger

log = get_logger("GravityViz")


def make_gravity_well_3d(star_mass_solar: float = 1.0,
                          planets: list = None, save=True) -> go.Figure:
    """
    3D gravity well surface — the classic 'rubber sheet' visualization.
    z = -GM / (r * c^2) — embedding diagram of Schwarzschild metric.
    """
    x = np.linspace(-5, 5, 120)
    y = np.linspace(-5, 5, 120)
    X, Y = np.meshgrid(x, y)
    R    = np.sqrt(X**2 + Y**2)
    R    = np.where(R < 0.05, 0.05, R)     # avoid singularity

    M    = star_mass_solar * M_SUN
    Z    = -G * M / (R * AU * 1e6)         # scaled for visualization

    # Colour by gravitational potential
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale=[
            [0.0,  "#000033"],
            [0.2,  "#003366"],
            [0.4,  "#006699"],
            [0.6,  "#0099cc"],
            [0.8,  "#ffcc00"],
            [1.0,  "#ff6600"],
        ],
        colorbar=dict(title="Potential", tickfont=dict(color="white"),
                      titlefont=dict(color="white")),
        opacity=0.85,
        contours=dict(
            z=dict(show=True, usecolormap=True,
                   highlightcolor="white", project_z=True),
        ),
        name="Gravity Well",
        hovertemplate="X: %{x:.2f} AU<br>Y: %{y:.2f} AU<br>"
                      "Potential: %{z:.3f}<extra></extra>",
    ))

    # Add orbital rings for planets
    if planets:
        for p in planets:
            orb = p.get("orbit_AU", 1.0)
            if orb > 5:
                continue
            theta = np.linspace(0, 2*np.pi, 200)
            px = orb * np.cos(theta)
            py = orb * np.sin(theta)
            pR = np.sqrt(px**2 + py**2)
            pR = np.where(pR < 0.05, 0.05, pR)
            pz = -G * M / (pR * AU * 1e6)
            col = "#00ff88" if p.get("in_habitable_zone") else "#ffffff"
            fig.add_trace(go.Scatter3d(
                x=px, y=py, z=pz + 0.02,
                mode="lines",
                line=dict(color=col, width=3),
                name=p.get("name", "Planet"),
                hoverinfo="skip",
            ))

    fig.update_layout(
        title=dict(text=f"Gravitational Well — {star_mass_solar:.1f} M-Sun Star",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#050510",
        scene=dict(
            xaxis=dict(title="X (AU)", color="white",
                       backgroundcolor="#050510",
                       gridcolor="rgba(255,255,255,0.1)"),
            yaxis=dict(title="Y (AU)", color="white",
                       backgroundcolor="#050510",
                       gridcolor="rgba(255,255,255,0.1)"),
            zaxis=dict(title="Gravitational Potential",
                       color="white", backgroundcolor="#050510",
                       gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="#050510",
            camera=dict(eye=dict(x=1.3, y=1.3, z=0.7)),
        ),
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=60, b=0),
        height=700,
    )

    if save:
        path = os.path.join(CHART_DIR, "gravity_well_3d.html")
        fig.write_html(path)
        log.info(f"Gravity well 3D -> {path}")
    return fig


def make_temperature_map(star_luminosity: float = 1.0,
                          grid_AU: float = 5.0, save=True) -> go.Figure:
    """
    2D temperature distribution map across the protoplanetary disk.
    T(r) = T_0 * (L/L_sun)^0.25 * (r/AU)^-0.5
    """
    n = 200
    x = np.linspace(-grid_AU, grid_AU, n)
    y = np.linspace(-grid_AU, grid_AU, n)
    X, Y = np.meshgrid(x, y)
    R    = np.sqrt(X**2 + Y**2)
    R    = np.where(R < 0.05, 0.05, R)

    T0 = 278 * star_luminosity ** 0.25
    T  = T0 * R ** (-0.5)
    T  = np.clip(T, 10, 10000)

    fig = go.Figure(data=go.Heatmap(
        x=x, y=y, z=T,
        colorscale=[
            [0.0,  "#000022"],
            [0.1,  "#00005a"],
            [0.2,  "#0000cc"],
            [0.35, "#0066ff"],
            [0.5,  "#00ccff"],
            [0.65, "#ffff00"],
            [0.8,  "#ff8800"],
            [0.9,  "#ff3300"],
            [1.0,  "#ffffff"],
        ],
        colorbar=dict(
            title="Temperature (K)",
            tickfont=dict(color="white"),
            titlefont=dict(color="white"),
        ),
        hovertemplate="X: %{x:.2f} AU<br>Y: %{y:.2f} AU<br>"
                      "T: %{z:.0f} K<extra></extra>",
    ))

    # Habitable zone ring
    theta = np.linspace(0, 2*np.pi, 300)
    hz_i  = 0.95 * star_luminosity**0.5
    hz_o  = 1.67 * star_luminosity**0.5
    for r, col, name in [
        (hz_i, "#00ff88", "HZ Inner"),
        (hz_o, "#00cc66", "HZ Outer"),
    ]:
        fig.add_trace(go.Scatter(
            x=r * np.cos(theta), y=r * np.sin(theta),
            mode="lines",
            line=dict(color=col, width=2, dash="dash"),
            name=name,
        ))

    # Frost line
    fig.add_trace(go.Scatter(
        x=3.0 * np.cos(theta), y=3.0 * np.sin(theta),
        mode="lines",
        line=dict(color="cyan", width=1.5, dash="dot"),
        name="Frost Line (3 AU)",
    ))

    fig.update_layout(
        title=dict(text="Disk Temperature Distribution Map",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#050510",
        plot_bgcolor="#050510",
        xaxis=dict(title="X (AU)", color="white",
                   gridcolor="rgba(255,255,255,0.1)", scaleanchor="y"),
        yaxis=dict(title="Y (AU)", color="white",
                   gridcolor="rgba(255,255,255,0.1)"),
        font=dict(color="white"),
        height=650,
        legend=dict(bgcolor="rgba(0,0,0,0.5)", font=dict(color="white")),
    )

    if save:
        path = os.path.join(CHART_DIR, "temperature_map.html")
        fig.write_html(path)
        log.info(f"Temperature map -> {path}")
    return fig


def make_orbital_velocity_field(star_mass_solar: float = 1.0,
                                 planets: list = None, save=True) -> go.Figure:
    """
    2D orbital velocity vector field.
    v(r) = sqrt(GM/r) — Keplerian velocity.
    """
    n   = 25
    lim = 5.0
    x   = np.linspace(-lim, lim, n)
    y   = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(x, y)
    R    = np.sqrt(X**2 + Y**2)
    R    = np.where(R < 0.1, 0.1, R)

    M  = star_mass_solar * M_SUN
    v  = np.sqrt(G * M / (R * AU))    # m/s

    # Direction: perpendicular to radial (tangential orbit)
    theta  = np.arctan2(Y, X)
    Vx     = -v * np.sin(theta)
    Vy     =  v * np.cos(theta)
    speed  = np.sqrt(Vx**2 + Vy**2)
    # Normalize arrows for display
    scale  = 0.3
    Ux     = Vx / (speed + 1e-10) * scale
    Uy     = Vy / (speed + 1e-10) * scale

    fig = go.Figure()

    # Colour background by orbital velocity
    bg_x = np.linspace(-lim, lim, 200)
    bg_y = np.linspace(-lim, lim, 200)
    BX, BY = np.meshgrid(bg_x, bg_y)
    BR     = np.sqrt(BX**2 + BY**2)
    BR     = np.where(BR < 0.05, 0.05, BR)
    BV     = np.sqrt(G * M / (BR * AU)) / 1e3    # km/s

    fig.add_trace(go.Heatmap(
        x=bg_x, y=bg_y, z=BV,
        colorscale="Plasma",
        colorbar=dict(title="Orbital Speed (km/s)",
                      tickfont=dict(color="white"),
                      titlefont=dict(color="white")),
        showscale=True,
        opacity=0.6,
        hoverinfo="skip",
    ))

    # Arrow vectors (quiver approximation using scatter)
    for i in range(n):
        for j in range(n):
            fig.add_trace(go.Scatter(
                x=[X[i,j], X[i,j] + Ux[i,j]],
                y=[Y[i,j], Y[i,j] + Uy[i,j]],
                mode="lines",
                line=dict(color="rgba(255,255,255,0.5)", width=1),
                showlegend=False, hoverinfo="skip",
            ))

    # Planet markers
    if planets:
        for p in planets:
            orb = p.get("orbit_AU", 1.0)
            if orb > lim:
                continue
            v_orb = np.sqrt(G * M / (orb * AU)) / 1e3
            col   = "#00ff88" if p.get("in_habitable_zone") else "#ff6347"
            fig.add_trace(go.Scatter(
                x=[orb], y=[0],
                mode="markers+text",
                marker=dict(size=12, color=col,
                            line=dict(width=2, color="white")),
                text=[f"{p['name']}<br>{v_orb:.1f} km/s"],
                textposition="top center",
                textfont=dict(color="white", size=9),
                name=p.get("name","Planet"),
            ))

    fig.update_layout(
        title=dict(text="Orbital Velocity Field (Keplerian)",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#050510",
        plot_bgcolor="#050510",
        xaxis=dict(title="X (AU)", color="white",
                   gridcolor="rgba(255,255,255,0.1)", scaleanchor="y"),
        yaxis=dict(title="Y (AU)", color="white",
                   gridcolor="rgba(255,255,255,0.1)"),
        font=dict(color="white"),
        height=650,
        showlegend=False,
    )

    if save:
        path = os.path.join(CHART_DIR, "orbital_velocity_field.html")
        fig.write_html(path)
        log.info(f"Orbital velocity field -> {path}")
    return fig
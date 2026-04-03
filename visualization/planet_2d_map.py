"""
2D Planet cross-section map and star diagram using Matplotlib.
Shows: inner core, outer core, mantle, crust, oceans, atmosphere.
Also: star internal structure (core, radiative, convective zones).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import os
from utils.config import CHART_DIR
from utils.logger import get_logger

log = get_logger("PlanetMap")


def draw_planet_cross_section(planet: dict, save=True):
    """
    Draw a 2D cross-section showing planetary layers.
    planet: dict with mass_earth, radius_earth, water_fraction,
            atm_pressure_kPa, eq_temp_K, habitability_score, CO2_frac
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8),
                              facecolor="#0a0a1a")
    ax  = axes[0]
    ax2 = axes[1]
    ax.set_facecolor("#0a0a1a")
    ax2.set_facecolor("#0a0a1a")

    mass   = planet.get("mass_earth", 1.0)
    water  = planet.get("water_fraction", 0.3)
    hab    = planet.get("habitability_score", 0.5)
    temp   = planet.get("eq_temp_K", 288)
    name   = planet.get("name", "Planet X")

    # Layer radii (proportional)
    R      = 1.0
    r_ic   = 0.20 * R    # inner core
    r_oc   = 0.35 * R    # outer core
    r_man  = 0.75 * R    # mantle
    r_cru  = 0.82 * R    # crust
    r_oce  = 0.82 + min(water, 0.5) * 0.08
    r_atm  = r_oce + 0.12 * min(planet.get("atm_pressure_kPa",101)/101, 3)

    def circle(ax, r, color, label, alpha=0.85, zorder=5):
        c = plt.Circle((0, 0), r, color=color, alpha=alpha, zorder=zorder)
        ax.add_patch(c)
        ax.text(0, r * 0.65, label, ha="center", va="center",
                color="white", fontsize=8, fontweight="bold", zorder=zorder+1)

    # Draw layers inside → out
    circle(ax, r_atm,  "#b0e0e6", "Atmosphere",  alpha=0.25, zorder=1)
    circle(ax, r_oce,  "#1e90ff", "Ocean",        alpha=0.5 if water>0.05 else 0, zorder=2)
    circle(ax, r_cru,  "#8b7355", "Crust",        alpha=0.9, zorder=3)
    circle(ax, r_man,  "#ff6347", "Mantle",       alpha=0.85, zorder=4)
    circle(ax, r_oc,   "#ff4500", "Outer Core",   alpha=0.9, zorder=5)
    circle(ax, r_ic,   "#ffd700", "Inner Core",   alpha=1.0, zorder=6)

    # Annotations
    ann_data = [
        (r_ic,  "Inner Core\n~5500°C solid Fe-Ni"),
        (r_oc,  "Outer Core\nLiquid Fe — Magnetic field"),
        (r_man, "Mantle\nConvecting silicates"),
        (r_cru, "Crust\n~30 km"),
        (r_oce, f"Ocean\n{water*100:.0f}% coverage"),
        (r_atm, "Atmosphere"),
    ]
    for i, (r, txt) in enumerate(ann_data):
        angle = np.radians(20 + i*18)
        ax.annotate(txt,
                    xy=(r * np.cos(angle), r * np.sin(angle)),
                    xytext=((r+0.2) * np.cos(angle), (r+0.25) * np.sin(angle)),
                    color="white", fontsize=7,
                    arrowprops=dict(color="white", arrowstyle="->", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", alpha=0.8))

    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"🪐 {name} — Cross Section\nHabitability: {hab:.2f}  |  T={temp:.0f}K",
                 color="white", fontsize=12, pad=10)

    # ── Info panel (right) ────────────────────────────────────────
    ax2.axis("off")
    info = [
        ("Planet Name",   name),
        ("Mass",          f"{mass:.2f} M⊕"),
        ("Radius",        f"{planet.get('radius_earth',1):.2f} R⊕"),
        ("Orbit",         f"{planet.get('orbit_AU',1):.3f} AU"),
        ("Eq. Temp",      f"{temp:.0f} K"),
        ("Water Cover",   f"{water*100:.1f}%"),
        ("Atm Pressure",  f"{planet.get('atm_pressure_kPa',101):.1f} kPa"),
        ("Magnetic Field",f"{planet.get('magnetic_field_uT',50):.1f} µT"),
        ("N₂ fraction",   f"{planet.get('N2_frac',0.78)*100:.1f}%"),
        ("O₂ fraction",   f"{planet.get('O2_frac',0.21)*100:.1f}%"),
        ("CO₂ fraction",  f"{planet.get('CO2_frac',0.0004)*100:.3f}%"),
        ("Habitability",  f"{'★'*int(hab*5)}  ({hab:.2f}/1.0)"),
        ("Star Type",     planet.get("star_type","G-type")),
        ("In HZ?",        "✅ YES" if planet.get("in_habitable_zone",0) else "❌ NO"),
    ]

    colors = ["#ffd700","#00ff88","#87ceeb","#da70d6",
              "#ff6347","#1e90ff","#98fb98","#ff69b4",
              "#b0e0e6","#90ee90","#ffe4b5","#00ff88","#f0e68c","#ff6347"]

    for i, (k, v) in enumerate(info):
        col = colors[i % len(colors)]
        ax2.text(0.05, 0.95 - i * 0.065, f"▸ {k}:", color="gray",
                 fontsize=10, transform=ax2.transAxes)
        ax2.text(0.52, 0.95 - i * 0.065, v, color=col,
                 fontsize=10, fontweight="bold", transform=ax2.transAxes)

    ax2.set_title("📊 Planet Data Sheet", color="white", fontsize=12, pad=10)

    plt.tight_layout(pad=1.5)
    if save:
        fname  = name.replace(" ","_")
        path   = os.path.join(CHART_DIR, f"planet_map_{fname}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
        plt.close()
        log.info(f"Planet map → {path}")
    return fig


def draw_star_internal_structure(star: dict, save=True):
    """
    2D cross-section of a star showing:
    Core, Radiative zone, Convective zone, Photosphere, Chromosphere, Corona.
    """
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    mass   = star.get("mass_solar", 1.0)
    temp   = star.get("temp_K", 5778)
    lum    = star.get("luminosity", 1.0)
    stype  = star.get("type", "G-type")

    # Layer radii + colours
    layers = [
        (0.25, "#ffff00", "Nuclear Core\n~1.5×10⁷ K\nH → He fusion"),
        (0.50, "#ff8800", "Radiative Zone\nPhotons random-walk\nfor ~100,000 yr"),
        (0.70, "#ff4400", "Convective Zone\nHot plasma rises\ncold sinks"),
        (0.85, "#ff9900", "Photosphere\nVisible surface\n~5778 K"),
        (0.92, "#ffddaa", "Chromosphere\n~10,000 K"),
        (1.00, "#ffffffaa","Corona\n>1,000,000 K"),
    ]

    for r, color, label in reversed(layers):
        c = plt.Circle((0,0), r, color=color,
                        alpha=0.75 if r < 1.0 else 0.2)
        ax.add_patch(c)

    # Labels with arrows
    for i, (r, _, label) in enumerate(layers):
        ang = np.radians(30 + i * 25)
        x0, y0 = r * 0.6 * np.cos(ang), r * 0.6 * np.sin(ang)
        x1, y1 = (r+0.2) * np.cos(ang), (r+0.2) * np.sin(ang)
        ax.annotate(label, xy=(x0, y0), xytext=(x1, y1),
                    color="white", fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="white", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.3", fc="#1a1a2e", alpha=0.85))

    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(
        f"⭐ {stype} Star Internal Structure\n"
        f"M={mass:.2f}M☉  T={temp:.0f}K  L={lum:.2f}L☉",
        color="white", fontsize=13, pad=12,
    )

    if save:
        path = os.path.join(CHART_DIR, f"star_structure_{stype.replace(' ','_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
        plt.close()
        log.info(f"Star structure map → {path}")
    return fig


def draw_habitable_zone_diagram(stars: list, save=True):
    """
    2D diagram showing habitable zones for multiple star types.
    X-axis = orbital distance (AU), Y-axis = star type.
    """
    from utils.config import HZ_INNER, HZ_OUTER

    fig, ax = plt.subplots(figsize=(14, 6), facecolor="#0a0a1a")
    ax.set_facecolor("#0d0d2b")

    yticks, ylabels = [], []
    for i, s in enumerate(stars):
        lum  = s.get("luminosity_solar", 1.0)
        hz_i = HZ_INNER * lum**0.5
        hz_o = HZ_OUTER * lum**0.5
        stype = s.get("type", f"Star {i+1}")
        col   = {"O-type":"#9bb0ff","B-type":"#aabfff","A-type":"#cad7ff",
                  "F-type":"#fff4e8","G-type":"#ffd700",
                  "K-type":"#ffa500","M-dwarf":"#ff4500"}.get(stype,"white")

        ax.barh(i, hz_o - hz_i, left=hz_i, height=0.5,
                color="#00ff88", alpha=0.45, label="HZ" if i==0 else "")
        ax.scatter([hz_i, hz_o], [i, i], color="white", s=30, zorder=5)
        ax.scatter([0.01 + lum**0.5 * 0.1], [i],
                   color=col, s=200, zorder=6,
                   marker="*", label=stype if i<7 else "")
        yticks.append(i)
        ylabels.append(stype)

    # Earth reference
    ax.axvline(1.0, color="cyan", ls="--", lw=1.5, label="1 AU (Earth)")
    ax.axvline(0.72, color="orange", ls=":", lw=1, label="Venus")
    ax.axvline(1.52, color="red",    ls=":", lw=1, label="Mars")

    ax.set_xscale("log")
    ax.set_xlabel("Orbital Distance (AU)", color="white")
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, color="white")
    ax.tick_params(colors="white")
    ax.set_title("🌿 Habitable Zone Diagram", color="white", fontsize=14)
    ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)
    ax.spines[:].set_color("gray")

    if save:
        path = os.path.join(CHART_DIR, "habitable_zone_diagram.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
        plt.close()
        log.info(f"HZ diagram → {path}")
    return fig

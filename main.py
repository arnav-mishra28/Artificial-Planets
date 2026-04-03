## 📄 `main.py`
"""
╔══════════════════════════════════════════════════════════════════╗
║          ARTIFICIAL PLANETS — Scientific ML Simulation           ║
║          All outputs → D:/ArtificialPlanets/outputs/             ║
╚══════════════════════════════════════════════════════════════════╝

Pipeline:
  1. Generate stellar + planetary datasets
  2. Train PINN (habitability)
  3. Train VAE + Diffusion (planet generation)
  4. Train Neural ODE (planet evolution)
  5. Train RL agent (orbital optimization)
  6. Train TGN (multi-planet dynamics)
  7. Simulate star lifecycles (birth → death)
  8. Simulate planet evolution over millions of years
  9. Render 3D space scene + star lifecycle 3D chart
 10. Render 2D planet maps + star cross-sections
 11. Render real-time dashboards
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

from utils.config import (N_PLANETS, N_STARS, STAR_TYPES, CHART_DIR,
                            VAE_LATENT_DIM, SIM_STEPS, SIM_DT)
from utils.logger import get_logger

from data.dataset_generator import load_or_generate
from simulation.star_lifecycle import Star
from simulation.planet_evolution import Planet
from visualization.space_3d import render_star_system, render_star_lifecycle_3d
from visualization.charts_realtime import (
    plot_habitability_dashboard, plot_star_lifecycle_curves,
    plot_planet_evolution, plot_disk_profile, plot_rl_rewards,
)
from visualization.planet_2d_map import (
    draw_planet_cross_section, draw_star_internal_structure,
    draw_habitable_zone_diagram,
)

log = get_logger("Main")


# ══════════════════════════════════════════════════════════════════
#  STEP 1 — Generate datasets
# ══════════════════════════════════════════════════════════════════
def step1_data():
    log.info("═"*60)
    log.info("STEP 1 — Generating stellar & planetary datasets")
    stars_df, planets_df = load_or_generate(n_stars=500)
    log.info(f"  Stars: {len(stars_df)} | Planets: {len(planets_df)}")
    return stars_df, planets_df


# ══════════════════════════════════════════════════════════════════
#  STEP 2 — Train PINN
# ══════════════════════════════════════════════════════════════════
def step2_pinn(planets_df: pd.DataFrame):
    log.info("═"*60)
    log.info("STEP 2 — Training Physics-Informed Neural Network (PINN)")
    from models.pinn import train_pinn

    feat_cols = ["star_mass","luminosity_solar" if "luminosity_solar" in planets_df
                 else "star_mass",
                 "orbit_AU","mass_earth","eq_temp_K",
                 "water_fraction","atm_pressure_kPa",
                 "magnetic_field_uT","is_rocky"]

    # Rebuild luminosity from star_mass if not present
    if "luminosity_solar" not in planets_df.columns:
        planets_df["luminosity_solar"] = planets_df["star_mass"].apply(
            lambda m: m**4 if 0.43 <= m <= 2.0 else
                      0.23*m**2.3 if m < 0.43 else 1.4*m**3.5
        )

    feat_cols = ["star_mass","luminosity_solar","orbit_AU","mass_earth",
                 "eq_temp_K","water_fraction","atm_pressure_kPa",
                 "magnetic_field_uT","is_rocky"]

    X = planets_df[feat_cols].fillna(0).values
    y = planets_df["habitability_score"].values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    pinn = train_pinn(X_s, y)
    log.info("PINN training complete.")
    return pinn, scaler


# ══════════════════════════════════════════════════════════════════
#  STEP 3 — Train VAE + Diffusion
# ══════════════════════════════════════════════════════════════════
def step3_generative(planets_df: pd.DataFrame):
    log.info("═"*60)
    log.info("STEP 3 — Training VAE + Diffusion Model")
    from models.vae import train_vae
    from models.diffusion import PlanetDiffusion

    feat_cols = ["orbit_AU","mass_earth","radius_earth","eq_temp_K",
                 "water_fraction","atm_pressure_kPa","magnetic_field_uT",
                 "N2_frac","O2_frac","CO2_frac","is_rocky","habitability_score"]
    X = planets_df[feat_cols].fillna(0).values

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)

    vae = train_vae(X_s)

    diff = PlanetDiffusion(feature_dim=X_s.shape[1])
    diff.train(X_s)

    log.info("VAE + Diffusion training complete.")
    return vae, diff, scaler


# ══════════════════════════════════════════════════════════════════
#  STEP 4 — Generate artificial planets
# ══════════════════════════════════════════════════════════════════
def step4_generate_planets(vae, diff, scaler, n=N_PLANETS):
    log.info("═"*60)
    log.info(f"STEP 4 — Generating {n} artificial planets")
    feat_cols = ["orbit_AU","mass_earth","radius_earth","eq_temp_K",
                 "water_fraction","atm_pressure_kPa","magnetic_field_uT",
                 "N2_frac","O2_frac","CO2_frac","is_rocky","habitability_score"]

    vae_raw  = vae.generate(n)
    diff_raw = diff.generate(n)

    # Blend VAE + Diffusion outputs
    blended  = 0.5 * vae_raw + 0.5 * diff_raw
    inv      = scaler.inverse_transform(blended)

    planets = []
    for i, row in enumerate(inv):
        orbit    = abs(row[0]) % 10 + 0.1
        mass     = abs(row[1]) % 20 + 0.1
        water    = float(np.clip(row[4], 0, 1))
        pressure = abs(row[5]) % 500
        mag      = abs(row[6]) % 200
        o2       = float(np.clip(row[8], 0, 0.35))
        lum      = 1.0   # assume G-type host

        hz_in  = 0.95 * lum**0.5
        hz_out = 1.67 * lum**0.5
        in_hz  = int(hz_in <= orbit <= hz_out)

        # Habitability
        score = 0.0
        if in_hz:              score += 0.25
        if 260 < abs(row[3]) < 390: score += 0.20
        if water > 0.05:       score += 0.15
        if 10 < pressure < 300: score += 0.10
        if mag > 5:            score += 0.05
        if 0.5 < mass < 5.0:  score += 0.10
        if o2 > 0.1:           score += 0.15

        p = {
            "name":              f"ArtPlanet-{i+1:03d}",
            "orbit_AU":          round(orbit, 3),
            "mass_earth":        round(mass, 2),
            "radius_earth":      round(abs(row[2]) % 10 + 0.3, 2),
            "eq_temp_K":         round(abs(row[3]) % 600 + 100, 1),
            "water_fraction":    round(water, 3),
            "atm_pressure_kPa":  round(pressure, 1),
            "magnetic_field_uT": round(mag, 1),
            "N2_frac":           round(float(np.clip(row[7], 0, 1)), 3),
            "O2_frac":           round(o2, 3),
            "CO2_frac":          round(float(np.clip(row[9], 0, 0.1)), 5),
            "is_rocky":          int(orbit < 3.0),
            "in_habitable_zone": in_hz,
            "star_luminosity_solar": lum,
            "star_type":         "G-type",
            "habitability_score": round(min(score, 1.0), 3),
            "star_idx":          0,
        }
        planets.append(p)
        log.info(f"  {p['name']}: orbit={p['orbit_AU']} AU | "
                 f"hab={p['habitability_score']} | HZ={bool(in_hz)}")

    return planets


# ══════════════════════════════════════════════════════════════════
#  STEP 5 — Star lifecycles
# ══════════════════════════════════════════════════════════════════
def step5_star_lifecycles():
    log.info("═"*60)
    log.info("STEP 5 — Simulating star lifecycles")
    lifecycles = {}
    for stype in ["G-type", "B-type", "M-dwarf"]:
        info = STAR_TYPES[stype]
        mass = np.mean(info["mass_range"])
        star = Star(mass, stype)
        hist = star.run_full_lifecycle()
        lifecycles[stype] = hist
        log.info(f"  {stype}: {len(hist)} lifecycle snapshots | "
                 f"Final stage: {hist[-1]['stage']}")
    return lifecycles


# ══════════════════════════════════════════════════════════════════
#  STEP 6 — Planet evolution (Neural ODE)
# ══════════════════════════════════════════════════════════════════
def step6_planet_evolution(planets: list):
    log.info("═"*60)
    log.info("STEP 6 — Simulating planet evolution over millions of years")
    evolutions = []
    for p in planets[:3]:   # evolve top 3
        planet = Planet(p)
        hist   = planet.evolve(steps=100, dt=5e5)
        evolutions.append((p["name"], hist))
        final = hist[-1]
        log.info(f"  {p['name']}: final hab={final['habitability_score']} "
                 f"| T={final['surface_temp_K']:.0f}K "
                 f"| O2={final.get('O2_frac',0)*100:.1f}%")
    return evolutions


# ══════════════════════════════════════════════════════════════════
#  STEP 7 — RL orbital optimization
# ══════════════════════════════════════════════════════════════════
def step7_rl(planets: list):
    log.info("═"*60)
    log.info("STEP 7 — RL orbital stability optimization")
    from models.rl_orbital import OrbitalRLAgent

    agent = OrbitalRLAgent()
    initial_states = []
    for p in planets:
        state = np.array([
            p["orbit_AU"],
            np.random.uniform(0, 0.3),        # eccentricity
            np.random.uniform(0, 10),          # inclination deg
            p["mass_earth"],
            p.get("star_luminosity_solar", 1.0),
        ], dtype=np.float32)
        initial_states.append(state)

    rewards = agent.train(initial_states)
    log.info(f"  RL complete. Final 50-ep avg reward: {np.mean(rewards[-50:]):.2f}")
    return rewards


# ══════════════════════════════════════════════════════════════════
#  STEP 8 — TGN (multi-planet system)
# ══════════════════════════════════════════════════════════════════
def step8_tgn(planets: list):
    log.info("═"*60)
    log.info("STEP 8 — Temporal Graph Network (multi-planet dynamics)")
    from models.temporal_graph import train_tgn, build_gravity_adjacency

    feat_cols = ["orbit_AU","mass_earth","eq_temp_K",
                 "water_fraction","atm_pressure_kPa","habitability_score"]
    N  = len(planets)
    T  = 20
    F  = len(feat_cols)

    # Build synthetic time-series (add small noise each step)
    base = np.array([[p.get(k,0) for k in feat_cols] for p in planets],
                     dtype=np.float32)
    X_seq = np.stack([base + np.random.randn(N, F) * 0.01 * t
                      for t in range(T)], axis=0)   # (T, N, F)

    orbits = np.array([p["orbit_AU"] for p in planets])
    adj    = build_gravity_adjacency(orbits)

    tgn = train_tgn(X_seq, adj)
    log.info("  TGN training complete.")
    return tgn


# ══════════════════════════════════════════════════════════════════
#  STEP 9 — 3D Visualizations
# ══════════════════════════════════════════════════════════════════
def step9_visualize_3d(planets: list, lifecycles: dict, stars_df: pd.DataFrame):
    log.info("═"*60)
    log.info("STEP 9 — Rendering 3D visualizations")

    # Build star scene data
    star_scene = []
    stypes = list(STAR_TYPES.keys())
    for i in range(N_STARS):
        stype = stypes[i % len(stypes)]
        info  = STAR_TYPES[stype]
        lum   = np.mean(info["mass_range"]) ** 4
        star_scene.append({
            "x": np.random.uniform(-30, 30),
            "y": np.random.uniform(-30, 30),
            "z": np.random.uniform(-5, 5),
            "type": stype,
            "mass_solar": np.mean(info["mass_range"]),
            "luminosity": lum,
            "temp_K": np.mean(info["temp_range"]),
        })

    render_star_system(star_scene, planets, show_nebula=True, save=True)

    for stype, hist in lifecycles.items():
        render_star_lifecycle_3d(hist, stype, save=True)


# ══════════════════════════════════════════════════════════════════
#  STEP 10 — 2D Maps + Charts
# ══════════════════════════════════════════════════════════════════
def step10_visualize_2d(planets: list, lifecycles: dict,
                         evolutions: list, rewards: list, stars_df: pd.DataFrame):
    log.info("═"*60)
    log.info("STEP 10 — Rendering 2D maps and real-time charts")

    # Habitability dashboard
    plot_habitability_dashboard(planets, save=True)

    # Star lifecycle curves
    for stype, hist in lifecycles.items():
        plot_star_lifecycle_curves(hist, stype, save=True)

    # Planet evolution charts
    for name, hist in evolutions:
        plot_planet_evolution(hist, name, save=True)

    # Disk profile
    plot_disk_profile(star_mass=1.0, save=True)

    # RL rewards
    plot_rl_rewards(rewards, save=True)

    # Planet 2D cross-sections
    for p in planets:
        draw_planet_cross_section(p, save=True)

    # Star cross-sections
    for stype, hist in lifecycles.items():
        draw_star_internal_structure({
            "type": stype,
            "mass_solar": STAR_TYPES[stype]["mass_range"][0],
            "temp_K": np.mean(STAR_TYPES[stype]["temp_range"]),
            "luminosity": STAR_TYPES[stype]["mass_range"][0] ** 4,
        }, save=True)

    # HZ diagram from sampled stars
    hz_stars = [
        {"type": t, "luminosity_solar": np.mean(i["mass_range"])**4}
        for t, i in STAR_TYPES.items()
    ]
    draw_habitable_zone_diagram(hz_stars, save=True)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    log.info("ARTIFICIAL PLANETS SIMULATION - START")
    log.info("All outputs -> D:/ArtificialPlanets/outputs/")

    stars_df, planets_df  = step1_data()
    pinn, pinn_scaler     = step2_pinn(planets_df)
    vae, diff, gen_scaler = step3_generative(planets_df)
    planets               = step4_generate_planets(vae, diff, gen_scaler)
    lifecycles            = step5_star_lifecycles()
    evolutions            = step6_planet_evolution(planets)
    rewards               = step7_rl(planets)
    tgn                   = step8_tgn(planets)
    step9_visualize_3d(planets, lifecycles, stars_df)
    step10_visualize_2d(planets, lifecycles, evolutions, rewards, stars_df)

    log.info("=" * 60)
    log.info("SIMULATION COMPLETE")
    log.info("Charts   -> D:/ArtificialPlanets/outputs/charts/")
    log.info("Models   -> D:/ArtificialPlanets/outputs/models_saved/")
    log.info("Logs     -> D:/ArtificialPlanets/outputs/logs/")
    log.info(f"Planets generated : {len(planets)}")
    log.info(f"Star types simulated: {list(lifecycles.keys())}")
    best = max(planets, key=lambda x: x["habitability_score"])
    log.info(f"Most habitable: {best['name']} | Score={best['habitability_score']}")


if __name__ == "__main__":
    main()
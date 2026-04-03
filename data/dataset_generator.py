"""
Generates synthetic but physically-grounded planetary and stellar datasets.
Based on: NASA Exoplanet Archive parameters, stellar evolution models,
          planetary formation theory (protoplanetary disk models).
"""
import numpy as np
import pandas as pd
from utils.config import (M_SUN, M_EARTH, AU, L_SUN, SIGMA, G,
                           HZ_INNER, HZ_OUTER, STAR_TYPES, CHART_DIR)
import os

rng = np.random.default_rng(42)


def stellar_luminosity(mass_solar: float) -> float:
    """Mass-Luminosity relation: L proportional to M^4 (main sequence approximation)."""
    if mass_solar < 0.43:
        return 0.23 * mass_solar ** 2.3
    elif mass_solar < 2.0:
        return mass_solar ** 4.0
    else:
        return 1.4 * mass_solar ** 3.5


def habitable_zone(luminosity_solar: float):
    """Returns (inner_AU, outer_AU) of habitable zone."""
    inner = HZ_INNER * luminosity_solar ** 0.5
    outer = HZ_OUTER * luminosity_solar ** 0.5
    return inner, outer


def blackbody_temp(luminosity_W: float, orbit_AU: float, albedo=0.3) -> float:
    """Equilibrium temperature of a planet (K)."""
    d = orbit_AU * AU
    T = ((luminosity_W * (1 - albedo)) / (16 * np.pi * 5.67e-8 * d**2)) ** 0.25
    return T


def generate_star_dataset(n=500) -> pd.DataFrame:
    """Generate n synthetic stars with physical parameters."""
    records = []
    star_keys = list(STAR_TYPES.keys())
    for _ in range(n):
        stype = rng.choice(star_keys)
        info  = STAR_TYPES[stype]
        mass  = rng.uniform(*info["mass_range"])
        lum   = stellar_luminosity(mass)
        temp  = rng.uniform(*info["temp_range"])

        # FIX: ensure low < high for lifetime uniform sampling
        lifetime = info["lifetime_gyr"]
        age_low  = min(0.001, lifetime * 0.01)  # always below lifetime
        age_high = lifetime
        if age_low >= age_high:
            age_low = age_high * 0.01
        age = rng.uniform(age_low, age_high)

        hz_in, hz_out = habitable_zone(lum)
        records.append({
            "type":               stype,
            "mass_solar":         mass,
            "luminosity_solar":   lum,
            "surface_temp_K":     temp,
            "age_gyr":            age,
            "hz_inner_AU":        hz_in,
            "hz_outer_AU":        hz_out,
            "lifetime_gyr":       lifetime,
        })
    return pd.DataFrame(records)


def generate_planet_dataset(stars: pd.DataFrame, planets_per_star=3) -> pd.DataFrame:
    """
    Generate synthetic planets from protoplanetary disk theory.
    Inner disk (< 3 AU)  -> rocky / terrestrial
    Outer disk (> 3 AU)  -> gas/ice giants
    """
    records = []
    for _, star in stars.iterrows():
        hz_in  = star["hz_inner_AU"]
        hz_out = star["hz_outer_AU"]
        lum    = star["luminosity_solar"] * 3.828e26

        for _ in range(planets_per_star):
            orbit_AU = rng.uniform(0.1, 10.0)
            is_rocky = orbit_AU < 3.0

            if is_rocky:
                mass_earth   = float(np.clip(rng.lognormal(0, 1.0), 0.05, 20))
                radius_earth = mass_earth ** 0.27
                density      = rng.uniform(3000, 6000)
                atm_pressure = rng.uniform(0, 200)
                water_frac   = rng.uniform(0, 0.5)
                mag_field    = rng.uniform(0, 100)
                n2  = rng.uniform(0.5, 0.85)
                o2  = rng.uniform(0, 0.25)
                co2 = rng.uniform(0, 0.05)
            else:
                mass_earth   = float(np.clip(rng.lognormal(4, 1.5), 10, 5000))
                radius_earth = mass_earth ** 0.55
                density      = rng.uniform(500, 2000)
                atm_pressure = rng.uniform(1e4, 1e7)
                water_frac   = rng.uniform(0, 1.0)
                mag_field    = rng.uniform(50, 5000)
                n2  = 0.0
                o2  = 0.0
                co2 = 0.0

            eq_temp = blackbody_temp(lum, orbit_AU)
            in_hz   = int(hz_in <= orbit_AU <= hz_out)

            score = _habitability_score(
                eq_temp, bool(in_hz), water_frac,
                atm_pressure, mag_field, mass_earth, is_rocky
            )

            records.append({
                "star_type":           star["type"],
                "star_mass":           star["mass_solar"],
                "luminosity_solar":    star["luminosity_solar"],
                "orbit_AU":            orbit_AU,
                "mass_earth":          mass_earth,
                "radius_earth":        radius_earth,
                "density_kgm3":        density,
                "eq_temp_K":           eq_temp,
                "atm_pressure_kPa":    atm_pressure,
                "water_fraction":      water_frac,
                "magnetic_field_uT":   mag_field,
                "in_habitable_zone":   in_hz,
                "is_rocky":            int(is_rocky),
                "habitability_score":  score,
                "N2_frac":             n2,
                "O2_frac":             o2,
                "CO2_frac":            co2,
            })
    return pd.DataFrame(records)


def _habitability_score(temp, in_hz, water, pressure, mag, mass, rocky) -> float:
    """Heuristic habitability score used as training label."""
    s = 0.0
    if rocky:                      s += 0.20
    if in_hz:                      s += 0.25
    if 260 < temp < 390:           s += 0.20
    if water > 0.05:               s += 0.15
    if 10 < pressure < 300:        s += 0.10
    if mag > 5:                    s += 0.05
    if 0.5 < mass < 5.0:           s += 0.05
    return min(s, 1.0)


def load_or_generate(n_stars=500):
    """Load cached datasets or generate fresh ones."""
    star_path   = os.path.join(CHART_DIR, "stars.csv")
    planet_path = os.path.join(CHART_DIR, "planets.csv")

    if os.path.exists(star_path) and os.path.exists(planet_path):
        return pd.read_csv(star_path), pd.read_csv(planet_path)

    stars   = generate_star_dataset(n_stars)
    planets = generate_planet_dataset(stars)
    stars.to_csv(star_path, index=False)
    planets.to_csv(planet_path, index=False)
    return stars, planets
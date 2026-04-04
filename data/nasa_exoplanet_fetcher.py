"""
NASA Exoplanet Archive data fetcher.
Downloads real confirmed exoplanet data and caches locally.
Source: https://exoplanetarchive.ipac.caltech.edu
"""
import requests
import pandas as pd
import os
import json
from utils.config import NASA_EXOPLANET_URL, DATA_CACHE
from utils.logger import get_logger

log = get_logger("NASA_Fetcher")

CACHE_FILE = os.path.join(DATA_CACHE, "nasa_exoplanets.csv")


def fetch_nasa_exoplanets(force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch confirmed exoplanets from NASA Exoplanet Archive TAP service.
    Returns DataFrame with: pl_name, pl_orbper, pl_rade, pl_bmasse,
                             pl_eqt, st_teff, st_mass, st_lum, st_rad
    Falls back to synthetic data if network unavailable.
    """
    if os.path.exists(CACHE_FILE) and not force_refresh:
        log.info(f"Loading NASA exoplanet data from cache: {CACHE_FILE}")
        df = pd.read_csv(CACHE_FILE)
        log.info(f"  Loaded {len(df)} exoplanets from cache.")
        return df

    log.info("Fetching NASA Exoplanet Archive data ...")
    try:
        resp = requests.get(NASA_EXOPLANET_URL, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            df   = pd.DataFrame(data)
            df.columns = [c.lower() for c in df.columns]

            # Rename to standard names
            rename = {
                "pl_name":    "planet_name",
                "pl_orbper":  "orbital_period_days",
                "pl_rade":    "radius_earth",
                "pl_bmasse":  "mass_earth",
                "pl_eqt":     "eq_temp_K",
                "st_teff":    "star_temp_K",
                "st_mass":    "star_mass_solar",
                "st_lum":     "star_lum_solar",
                "st_rad":     "star_radius_solar",
            }
            df.rename(columns=rename, inplace=True)
            df.dropna(subset=["radius_earth", "mass_earth"], inplace=True)
            df.to_csv(CACHE_FILE, index=False)
            log.info(f"  Fetched {len(df)} exoplanets -> saved to {CACHE_FILE}")
            return df
        else:
            log.warning(f"NASA API returned status {resp.status_code}. Using synthetic fallback.")
    except Exception as e:
        log.warning(f"Could not reach NASA API: {e}. Using synthetic fallback.")

    return _synthetic_fallback()


def _synthetic_fallback() -> pd.DataFrame:
    """Return a synthetic dataset mimicking NASA archive structure."""
    import numpy as np
    rng = np.random.default_rng(42)
    n   = 500
    log.info("  Generating synthetic NASA-like exoplanet fallback dataset.")
    return pd.DataFrame({
        "planet_name":          [f"Synth-{i:04d}b" for i in range(n)],
        "orbital_period_days":  rng.uniform(1, 1000, n),
        "radius_earth":         rng.lognormal(0.3, 0.8, n),
        "mass_earth":           rng.lognormal(1.0, 1.2, n),
        "eq_temp_K":            rng.uniform(100, 2500, n),
        "star_temp_K":          rng.uniform(2500, 50000, n),
        "star_mass_solar":      rng.uniform(0.1, 10, n),
        "star_lum_solar":       rng.uniform(0.001, 100, n),
        "star_radius_solar":    rng.uniform(0.1, 5, n),
    })


def compute_habitability_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute binary habitability label for NASA dataset.
    1 = potentially habitable, 0 = not habitable.
    """
    df = df.copy()
    df["in_hz"] = 0
    df["habitable"] = 0

    for i, row in df.iterrows():
        try:
            lum = float(row.get("star_lum_solar", 1.0) or 1.0)
            hz_i = 0.95 * lum ** 0.5
            hz_o = 1.67 * lum ** 0.5
            # Convert orbital period to AU using Kepler's 3rd law
            m_star = float(row.get("star_mass_solar", 1.0) or 1.0)
            period_yr = float(row.get("orbital_period_days", 365) or 365) / 365.25
            orbit_AU  = (m_star * period_yr ** 2) ** (1/3)

            in_hz  = hz_i <= orbit_AU <= hz_o
            temp   = float(row.get("eq_temp_K", 288) or 288)
            radius = float(row.get("radius_earth", 1.0) or 1.0)

            habitable = int(
                in_hz and
                (200 < temp < 400) and
                (0.5 < radius < 2.5)
            )
            df.at[i, "in_hz"]     = int(in_hz)
            df.at[i, "habitable"] = habitable
            df.at[i, "orbit_AU"]  = orbit_AU
        except Exception:
            continue

    log.info(f"  Habitability labels: {df['habitable'].sum()} habitable / {len(df)} total")
    return df
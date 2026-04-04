"""
ESA Gaia data fetcher via ADQL TAP query.
Fetches stellar parameters: parallax, proper motion, temperature,
luminosity, radius for nearby stars.
Source: https://gea.esac.esa.int
"""
import requests
import pandas as pd
import os
from utils.config import GAIA_URL, DATA_CACHE
from utils.logger import get_logger

log = get_logger("Gaia_Fetcher")

CACHE_FILE = os.path.join(DATA_CACHE, "gaia_stars.csv")

# ADQL query for Gaia DR3 stellar parameters
GAIA_QUERY = """
SELECT TOP 1000
    source_id,
    ra, dec,
    parallax,
    phot_g_mean_mag,
    bp_rp,
    teff_gspphot AS teff_K,
    logg_gspphot AS logg,
    mh_gspphot AS metallicity,
    distance_gspphot AS distance_pc,
    lum_flame AS luminosity_solar,
    radius_flame AS radius_solar,
    age_flame AS age_gyr
FROM gaiadr3.astrophysical_parameters
WHERE teff_gspphot IS NOT NULL
  AND lum_flame IS NOT NULL
  AND distance_gspphot < 1000
ORDER BY distance_gspphot ASC
"""


def fetch_gaia_stars(force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch nearby stellar data from ESA Gaia DR3.
    Falls back to synthetic data if network unavailable.
    """
    if os.path.exists(CACHE_FILE) and not force_refresh:
        log.info(f"Loading Gaia data from cache: {CACHE_FILE}")
        df = pd.read_csv(CACHE_FILE)
        log.info(f"  Loaded {len(df)} Gaia stars.")
        return df

    log.info("Fetching ESA Gaia DR3 stellar data ...")
    params = {
        "REQUEST": "doQuery",
        "LANG":    "ADQL",
        "FORMAT":  "json",
        "QUERY":   GAIA_QUERY,
    }
    try:
        resp = requests.get(GAIA_URL, params=params, timeout=45)
        if resp.status_code == 200:
            raw  = resp.json()
            cols = [c["name"] for c in raw["metadata"]]
            rows = raw["data"]
            df   = pd.DataFrame(rows, columns=cols)
            df.to_csv(CACHE_FILE, index=False)
            log.info(f"  Fetched {len(df)} Gaia stars -> {CACHE_FILE}")
            return df
        else:
            log.warning(f"Gaia API returned {resp.status_code}. Using synthetic fallback.")
    except Exception as e:
        log.warning(f"Could not reach Gaia API: {e}. Using synthetic fallback.")

    return _gaia_synthetic_fallback()


def _gaia_synthetic_fallback() -> pd.DataFrame:
    """Synthetic Gaia-like stellar catalogue."""
    import numpy as np
    rng = np.random.default_rng(99)
    n   = 1000
    log.info("  Generating synthetic Gaia fallback dataset.")
    temps = rng.uniform(2500, 40000, n)
    lums  = (temps / 5778) ** 4
    radii = (lums ** 0.25)
    return pd.DataFrame({
        "source_id":       [f"GAIA_{i:010d}" for i in range(n)],
        "teff_K":          temps,
        "luminosity_solar": lums,
        "radius_solar":     radii,
        "metallicity":      rng.normal(0.0, 0.3, n),
        "age_gyr":          rng.uniform(0.01, 13.5, n),
        "distance_pc":      rng.uniform(5, 1000, n),
        "logg":             rng.uniform(0.5, 5.5, n),
    })
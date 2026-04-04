"""
JWST and Hubble Space Telescope dataset loader.
Uses astroquery to access MAST (Mikulski Archive for Space Telescopes).
Loads spectroscopic and photometric data for exoplanet atmospheres.
"""
import pandas as pd
import numpy as np
import os
from utils.config import DATA_CACHE
from utils.logger import get_logger

log = get_logger("JWST_Loader")

CACHE_FILE = os.path.join(DATA_CACHE, "jwst_atmospheres.csv")


def fetch_jwst_atmosphere_data(force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch JWST transmission spectroscopy data for known exoplanets.
    Uses astroquery.mast if available, otherwise uses synthetic data.
    """
    if os.path.exists(CACHE_FILE) and not force_refresh:
        log.info(f"Loading JWST data from cache: {CACHE_FILE}")
        return pd.read_csv(CACHE_FILE)

    log.info("Fetching JWST/Hubble atmosphere spectroscopy data ...")
    try:
        from astroquery.mast import Observations
        obs = Observations.query_criteria(
            obs_collection="JWST",
            dataproduct_type="spectrum",
            intentType="science",
        )
        if obs is not None and len(obs) > 0:
            df = obs.to_pandas()[["target_name", "t_exptime",
                                   "wavelength_region", "filters",
                                   "proposal_id"]].head(200)
            df.to_csv(CACHE_FILE, index=False)
            log.info(f"  Loaded {len(df)} JWST observations.")
            return df
    except Exception as e:
        log.warning(f"astroquery/MAST unavailable: {e}. Using synthetic fallback.")

    return _jwst_synthetic_fallback()


def _jwst_synthetic_fallback() -> pd.DataFrame:
    """
    Synthetic transmission spectra data mimicking JWST NIRSpec output.
    Columns: wavelength_um, transit_depth_ppm, molecule, planet_name
    """
    rng        = np.random.default_rng(7)
    wavelength = np.linspace(0.6, 5.3, 300)    # NIRSpec range in microns
    molecules  = ["H2O", "CO2", "CH4", "O3", "NH3", "H2O", "CO2"]
    records    = []

    for planet_id in range(10):
        # Random atmosphere composition
        h2o_depth  = rng.uniform(50, 300)
        co2_depth  = rng.uniform(10, 150)
        ch4_depth  = rng.uniform(0,  80)
        noise      = rng.normal(0, 15, len(wavelength))

        # Simple model: absorption features at known wavelengths
        depth = np.ones(len(wavelength)) * 200 + noise
        # H2O features at 1.4, 1.9, 2.7 um
        for center in [1.4, 1.9, 2.7]:
            mask = np.abs(wavelength - center) < 0.15
            depth[mask] += h2o_depth
        # CO2 at 4.3 um
        mask = np.abs(wavelength - 4.3) < 0.2
        depth[mask] += co2_depth
        # CH4 at 3.3 um
        mask = np.abs(wavelength - 3.3) < 0.15
        depth[mask] += ch4_depth

        for w, d in zip(wavelength, depth):
            records.append({
                "planet_name":         f"SynPlanet-{planet_id:02d}",
                "wavelength_um":        round(w, 4),
                "transit_depth_ppm":    round(max(d, 0), 2),
                "h2o_signal":           h2o_depth > 100,
                "co2_signal":           co2_depth > 50,
                "ch4_signal":           ch4_depth > 30,
            })

    df = pd.DataFrame(records)
    df.to_csv(CACHE_FILE, index=False)
    log.info(f"  Generated {len(df)} synthetic JWST spectra rows for 10 planets.")
    return df


def plot_transmission_spectrum(df: pd.DataFrame, planet_name: str,
                                save_path: str = None):
    """Plot transmission spectrum for a given planet."""
    import plotly.graph_objects as go
    from utils.config import CHART_DIR

    pdata = df[df["planet_name"] == planet_name]
    if pdata.empty:
        log.warning(f"No spectrum data for {planet_name}")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pdata["wavelength_um"],
        y=pdata["transit_depth_ppm"],
        mode="lines",
        line=dict(color="#00ff88", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,255,136,0.1)",
        name="Transit Depth",
    ))

    # Molecule labels
    molecule_lines = {
        "H2O": ([1.4, 1.9, 2.7], "#1e90ff"),
        "CO2": ([4.3],            "#ff6347"),
        "CH4": ([3.3],            "#ffd700"),
    }
    for mol, (wls, col) in molecule_lines.items():
        for wl in wls:
            fig.add_vline(x=wl, line_dash="dot", line_color=col,
                          annotation_text=mol,
                          annotation_font_color=col,
                          annotation_font_size=10)

    fig.update_layout(
        title=f"JWST Transmission Spectrum - {planet_name}",
        xaxis_title="Wavelength (microns)",
        yaxis_title="Transit Depth (ppm)",
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0d0d2b",
        font=dict(color="white"),
        height=500,
    )

    if save_path:
        fig.write_html(save_path)
        log.info(f"Spectrum saved -> {save_path}")
    return fig
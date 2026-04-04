"""
Global configuration — auto-detects project root.
Works from ANY folder location.
"""
import os
import torch

# ── Auto-detect project root (wherever config.py lives) ──────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Output directories ────────────────────────────────────────────
OUTPUT_DIR  = os.path.join(ROOT_DIR, "outputs")
CHART_DIR   = os.path.join(OUTPUT_DIR, "charts")
MODEL_DIR   = os.path.join(OUTPUT_DIR, "models_saved")
LOG_DIR     = os.path.join(OUTPUT_DIR, "logs")
THREEJS_DIR = os.path.join(OUTPUT_DIR, "threejs")
DATA_CACHE  = os.path.join(OUTPUT_DIR, "data_cache")

# ── Create all directories on import ─────────────────────────────
for _d in [OUTPUT_DIR, CHART_DIR, MODEL_DIR, LOG_DIR, THREEJS_DIR, DATA_CACHE]:
    os.makedirs(_d, exist_ok=True)

# ── Physical Constants (SI) ───────────────────────────────────────
G        = 6.674e-11
SIGMA    = 5.67e-8
K_B      = 1.38e-23
H_PLANCK = 6.626e-34
C_LIGHT  = 3.0e8
AU       = 1.496e11
PC       = 3.086e16
M_SUN    = 1.989e30
R_SUN    = 6.957e8
L_SUN    = 3.828e26
YEAR     = 3.156e7
M_EARTH  = 5.972e24
R_EARTH  = 6.371e6
M_JUP    = 1.898e27
R_JUP    = 7.149e7

# ── Star Classification ───────────────────────────────────────────
STAR_TYPES = {
    "O-type":  {"mass_range": (16.0, 150.), "temp_range": (30000, 50000), "lifetime_gyr": 0.01,  "color": "#9bb0ff"},
    "B-type":  {"mass_range": (2.10, 16.0), "temp_range": (10000, 30000), "lifetime_gyr": 0.1,   "color": "#aabfff"},
    "A-type":  {"mass_range": (1.40, 2.10), "temp_range": (7500,  10000), "lifetime_gyr": 2.0,   "color": "#cad7ff"},
    "F-type":  {"mass_range": (1.04, 1.40), "temp_range": (6000,  7500),  "lifetime_gyr": 4.0,   "color": "#f8f7ff"},
    "G-type":  {"mass_range": (0.80, 1.04), "temp_range": (5300,  6000),  "lifetime_gyr": 10.0,  "color": "#ffd700"},
    "K-type":  {"mass_range": (0.45, 0.80), "temp_range": (3900,  5300),  "lifetime_gyr": 30.0,  "color": "#ffa500"},
    "M-dwarf": {"mass_range": (0.08, 0.45), "temp_range": (2400,  3900),  "lifetime_gyr": 100.0, "color": "#ff4500"},
}

# ── Habitable Zone ────────────────────────────────────────────────
HZ_INNER = 0.95
HZ_OUTER = 1.67

# ── Atmospheric reference (Earth) ────────────────────────────────
EARTH_ATM = {
    "N2":  0.7808,
    "O2":  0.2095,
    "Ar":  0.0093,
    "CO2": 0.000415,
    "H2O": 0.01,
}

# ── Radiation constants ───────────────────────────────────────────
UV_FLUX_SUN = 1361.0
XUV_SUN     = 4.64e-4

# ── ML Hyperparameters ────────────────────────────────────────────
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
VAE_LATENT_DIM  = 128
DIFFUSION_STEPS = 1000
PINN_LAYERS     = [128, 256, 256, 128, 64]
NEURAL_ODE_DIM  = 64
RL_EPISODES     = 1000
TGN_HIDDEN      = 128
BATCH_SIZE      = 64
LR              = 1e-3
EPOCHS          = 150
CLASSIFIER_LAYERS = [64, 128, 64, 32]

# ── Simulation parameters ────────────────────────────────────────
N_PLANETS  = 8
SIM_STEPS  = 300
SIM_DT     = 1e6
N_STARS    = 5

# ── NASA / ESA API endpoints ─────────────────────────────────────
NASA_EXOPLANET_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+pl_name,pl_orbper,pl_rade,pl_bmasse,"
    "pl_eqt,st_teff,st_mass,st_lum,st_rad+from+pscomppars"
    "&format=json"
)
GAIA_URL = "https://gea.esac.esa.int/tap-server/tap/sync"

# ── Debug print so you can confirm paths on startup ──────────────
if __name__ == "__main__":
    print(f"ROOT_DIR   : {ROOT_DIR}")
    print(f"OUTPUT_DIR : {OUTPUT_DIR}")
    print(f"CHART_DIR  : {CHART_DIR}")
    print(f"LOG_DIR    : {LOG_DIR}")
    print(f"THREEJS_DIR: {THREEJS_DIR}")
    print(f"DATA_CACHE : {DATA_CACHE}")
    print(f"DEVICE     : {DEVICE}")
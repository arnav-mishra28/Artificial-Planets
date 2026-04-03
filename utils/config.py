"""
Global configuration — all paths point to D:/Artificial Planets/
"""
import os

ROOT_DIR   = "D:/ArtificialPlanets"
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
CHART_DIR  = os.path.join(OUTPUT_DIR, "charts")
MODEL_DIR  = os.path.join(OUTPUT_DIR, "models_saved")
LOG_DIR    = os.path.join(OUTPUT_DIR, "logs")

for _d in [OUTPUT_DIR, CHART_DIR, MODEL_DIR, LOG_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── Physical Constants (SI) ───────────────────────────────────────
G       = 6.674e-11   # Gravitational constant  (m³ kg⁻¹ s⁻²)
SIGMA   = 5.67e-8     # Stefan-Boltzmann        (W m⁻² K⁻⁴)
K_B     = 1.38e-23    # Boltzmann constant      (J K⁻¹)
AU      = 1.496e11    # 1 Astronomical Unit     (m)
M_SUN   = 1.989e30    # Solar mass              (kg)
R_SUN   = 6.957e8     # Solar radius            (m)
L_SUN   = 3.828e26    # Solar luminosity        (W)
YEAR    = 3.156e7     # Seconds per year
M_EARTH = 5.972e24    # Earth mass              (kg)
R_EARTH = 6.371e6     # Earth radius            (m)

# ── Star Classification ───────────────────────────────────────────
STAR_TYPES = {
    "M-dwarf": {"mass_range":(0.08,0.45), "temp_range":(2400,3900),  "lifetime_gyr":100},
    "K-type":  {"mass_range":(0.45,0.80), "temp_range":(3900,5300),  "lifetime_gyr":30},
    "G-type":  {"mass_range":(0.80,1.04), "temp_range":(5300,6000),  "lifetime_gyr":10},
    "F-type":  {"mass_range":(1.04,1.40), "temp_range":(6000,7500),  "lifetime_gyr":4},
    "A-type":  {"mass_range":(1.40,2.10), "temp_range":(7500,10000), "lifetime_gyr":2},
    "B-type":  {"mass_range":(2.10,16.0), "temp_range":(10000,30000),"lifetime_gyr":0.1},
    "O-type":  {"mass_range":(16.0,150.), "temp_range":(30000,50000),"lifetime_gyr":0.01},
}

# ── Habitable Zone ────────────────────────────────────────────────
HZ_INNER = 0.95   # AU × sqrt(L/L_sun)
HZ_OUTER = 1.67

# ── ML Hyperparameters ────────────────────────────────────────────
DEVICE          = "cpu"   # set "cuda" for GPU
VAE_LATENT_DIM  = 64
DIFFUSION_STEPS = 1000
PINN_LAYERS     = [64, 128, 128, 64]
NEURAL_ODE_DIM  = 32
RL_EPISODES     = 500
TGN_HIDDEN      = 64
BATCH_SIZE      = 32
LR              = 1e-3
EPOCHS          = 100

# ── Simulation ────────────────────────────────────────────────────
N_PLANETS   = 5       # planets generated per run
SIM_STEPS   = 200     # time-steps for evolution
SIM_DT      = 1e6     # years per step
N_STARS     = 3       # stars in 3D scene

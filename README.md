Physics-informed ML simulation of artificial planet generation, star lifecycles, atmospheric chemistry, supernova blast waves and black hole formation — powered by real NASA, ESA Gaia and JWST data.

# 🌌 Artificial Planets — Research-Grade Scientific ML Simulation

<div align="center">

![Banner](https://img.shields.io/badge/Status-Active%20Development-brightgreen?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=for-the-badge&logo=pytorch&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-r128-black?style=for-the-badge&logo=threedotjs&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.14+-purple?style=for-the-badge&logo=plotly&logoColor=white)
![Dash](https://img.shields.io/badge/Dash-2.10+-cyan?style=for-the-badge&logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

<br>

> **A fully scientific, physics-informed machine learning system that generates artificial
> planets capable of supporting life, simulates complete star lifecycles from nebula to
> black hole, and renders everything in a live interactive 3D universe —
> powered by real NASA, ESA Gaia, and JWST data.**

<br>

[Live Dashboard](#live-dashboard) •
[Features](#features) •
[Architecture](#architecture) •
[ML Models](#ml-models-used) •
[Physics Engine](#physics-engine) •
[Data Sources](#real-data-sources) •
[Getting Started](#getting-started) •
[Output Files](#output-files) •
[Roadmap](#roadmap)

</div>

---

## Overview

**Artificial Planets** is a research-grade simulation and deep learning project
that combines astrophysics, planetary science, atmospheric chemistry, and
state-of-the-art machine learning to:

- 🌠 **Simulate complete star lifecycles** — nebula collapse → protostar →
  main sequence → red giant → supernova / white dwarf / neutron star / black hole
- 🪐 **Generate artificial planets** that could support life using
  VAE + Diffusion generative models constrained by real physics
- 🧠 **Predict habitability** using Physics-Informed Neural Networks (PINNs)
  trained on NASA exoplanet data
- ☢️ **Model radiation environments** — UV, XUV flux, atmospheric erosion,
  ozone layer, stellar wind pressure
- 🧪 **Simulate atmospheric chemistry** — photolysis, biological O2 production,
  volcanic outgassing, greenhouse forcing
- 💥 **Simulate supernova blast waves** (Sedov-Taylor model) and black hole
  formation with full Kerr/Schwarzschild physics
- 📡 **Ingest real telescope data** from NASA Exoplanet Archive, ESA Gaia DR3,
  and JWST/Hubble (MAST)
- 🌐 **Render everything** in a live Three.js 3D scene + 9-tab Dash dashboard

---

## Live Dashboard

After running `python main.py`, **two browser windows open automatically:**

### 1. Dash Dashboard — `http://localhost:8050`

| Tab | What You See |
|-----|-------------|
| **3D Space Scene** | Interactive nebula, host star, all planets with orbits, habitable zone ring |
| **Star Birth → Death** | Animated 3D HR-diagram — press Play to watch full lifecycle evolve |
| **Artificial Planets** | 3D textured globes for every AI-generated planet with hover data |
| **Planet Maps (2D)** | Cross-section diagrams — inner core → outer core → mantle → crust → ocean → atmosphere |
| **Star Structure (2D)** | Internal structure of each simulated star type |
| **Habitability Analysis** | 9-panel dashboard — scores, temperature, water, O2, magnetic field, HZ status |
| **Planet Evolution** | Every planet feature changing over millions of years |
| **Disk + RL Rewards** | Protoplanetary disk profiles + RL orbital optimization learning curve |
| **Habitable Zones** | HZ comparison across all 7 star types with Earth/Venus/Mars reference |

### 2. Three.js Scene — `outputs/threejs/artificial_planets_3d.html`

- Fully self-contained HTML — works **offline in any browser**
- Animated orbiting planets with Keplerian speeds
- Pulsing star with triple-layer glow
- 12,000-star background + nebula particle cloud
- Click any planet for full scientific data
- Left drag rotate • Right drag pan • Scroll zoom • Double-click reset

---

## Features
✅ Physics-Informed Neural Networks (PINNs) — habitability with physical constraints ✅ Variational Autoencoder (VAE) — generate diverse planet configs ✅ Denoising Diffusion Model (DDPM) — planet structure generation ✅ Neural ODE — planet evolution over millions of years ✅ Reinforcement Learning (PPO-style) — orbital stability optimization ✅ Temporal Graph Network (TGN) — multi-planet gravitational dynamics ✅ Binary Habitability Classifier — habitable / not habitable ✅ N-body Leapfrog Integrator — energy-conserving orbital mechanics ✅ Sedov-Taylor Supernova Blast Wave — shockwave radius, temp, velocity ✅ Kerr/Schwarzschild Black Hole Physics — ISCO, ergosphere, Hawking radiation ✅ Atmospheric Chemistry Evolution — photolysis, biology, volcanism ✅ Radiation Modeling — UV, XUV, Jeans escape, ozone ✅ Protoplanetary Disk Model — surface density, temperature, scale height ✅ NASA Exoplanet Archive integration — real confirmed exoplanet data ✅ ESA Gaia DR3 integration — real stellar parameters ✅ JWST/Hubble MAST integration — transmission spectroscopy ✅ Three.js 3D Renderer — browser-based, no install needed ✅ Plotly Interactive Charts — fully zoomable, hoverable ✅ NetworkX Stellar Evolution Tree — full branching lifecycle diagram ✅ Gravity Well 3D Surface — Schwarzschild embedding diagram ✅ Temperature Distribution Heat Map — disk thermal profile ✅ Orbital Velocity Vector Field — Keplerian flow visualization ✅ JWST Transmission Spectra — H2O, CO2, CH4 absorption features ✅ Auto-detecting project root — works from any folder location ✅ UTF-8 safe logging — works on Windows + Linux + Mac

---

## Architecture

D:\MY WORK\Artificial Planets
│ ├── main.py ← Master pipeline (16 steps) ├── requirements.txt ├── README.md │ ├── utils/ │ ├── config.py ← Auto-detecting paths + all constants │ └── logger.py ← UTF-8 safe logger │ ├── data/ │ ├── dataset_generator.py ← Synthetic stellar + planetary datasets │ ├── nasa_exoplanet_fetcher.py ← NASA Exoplanet Archive TAP API │ ├── esa_gaia_fetcher.py ← ESA Gaia DR3 ADQL TAP query │ └── jwst_hubble_loader.py ← JWST/Hubble MAST spectroscopy loader │ ├── core/ ← Physics Engine │ ├── gravity.py ← N-body Leapfrog + orbital mechanics │ ├── thermodynamics.py ← Stefan-Boltzmann, Planck, greenhouse │ ├── fluid_dynamics.py ← Protoplanetary disk + atmosphere dynamics │ ├── radiation.py ← UV/XUV flux, Jeans escape, ozone, stellar wind │ └── atmospheric_chemistry.py ← Photolysis, biology, volcanism reactions │ ├── models/ ← All ML / DL Models │ ├── pinn.py ← Physics-Informed Neural Network │ ├── vae.py ← Variational Autoencoder │ ├── diffusion.py ← Denoising Diffusion Probabilistic Model │ ├── neural_ode.py ← Neural Ordinary Differential Equations │ ├── rl_orbital.py ← Reinforcement Learning orbital optimizer │ ├── temporal_graph.py ← Temporal Graph Network │ ├── habitability_classifier.py ← Binary habitable / not habitable │ └── chemical_evolution_model.py ← Atmospheric chemistry ML model │ ├── simulation/ │ ├── star_lifecycle.py ← Full star birth → death simulator │ ├── planet_evolution.py ← Planet evolution over millions of years │ ├── nbody_system.py ← Full N-body solar system simulation │ ├── supernova_blast.py ← Sedov-Taylor blast wave model │ ├── black_hole_formation.py ← Kerr/Schwarzschild BH physics │ └── galaxy_environment.py ← Galaxy-scale environment │ ├── visualization/ │ ├── space_3d.py ← 3D Plotly space scene │ ├── charts_realtime.py ← Real-time Plotly charts │ ├── planet_2d_map.py ← 2D Matplotlib cross-sections │ ├── dashboard.py ← 9-tab Dash live dashboard │ ├── threejs_export.py ← Self-contained Three.js HTML exporter │ ├── star_evolution_tree.py ← NetworkX + Plotly evolution tree │ ├── gravity_field_viz.py ← Gravity well, temp map, velocity field │ └── pyvista_renderer.py ← PyVista scientific 3D renderer │ └── outputs/ ← All generated files (auto-created) ├── charts/ ← HTML + PNG visualizations ├── models_saved/ ← Trained model weights (.pt) ├── logs/ ← Run logs (.log) ├── threejs/ ← Three.js HTML scene └── data_cache/ ← NASA / ESA / JWST cached data (.csv)

---

## ML Models Used

| Model | Purpose | Input | Output |
|-------|---------|-------|--------|
| **PINN** | Habitability prediction with physics constraints | Star + planet params | Score 0–1 |
| **VAE** | Generate diverse planet configurations | Planet feature vector | Latent space samples |
| **DDPM** | Planet structure generation via denoising | Gaussian noise | Planet features |
| **Neural ODE** | Continuous planet evolution dynamics | Initial planet state | State trajectory |
| **PPO-style RL** | Orbital stability optimization | Orbit + mass state | Orbit adjustments |
| **TGN** | Multi-planet gravitational system dynamics | (T, N, F) time series | Habitability per planet per time |
| **Binary Classifier** | Habitable / Not habitable label | NASA exoplanet features | 0 or 1 |

---

## Physics Engine

### Gravity (`core/gravity.py`)
- **N-body Leapfrog integration** — energy-conserving
- Circular orbital velocity: $v = \sqrt{GM/r}$
- Roche limit, Hill sphere radius

### Thermodynamics (`core/thermodynamics.py`)
- **Stefan-Boltzmann** luminosity: $L = 4\pi R^2 \sigma T^4$
- **Planck blackbody** spectrum $B_\lambda(T)$
- Kelvin-Helmholtz and nuclear timescales
- Greenhouse forcing: $\Delta T = 5.35 \ln(CO_2/CO_{2,0}) \times 0.8$

### Fluid Dynamics (`core/fluid_dynamics.py`)
- Disk surface density: $\Sigma(r) = \Sigma_0 (r/r_0)^{-1.5}$
- Sound speed, scale height, Shakura-Sunyaev viscosity
- Atmospheric scale height: $H = R_{gas} T / (\mu g)$

### Radiation (`core/radiation.py`)
- UV/XUV stellar flux: $F = L / 4\pi d^2$
- XUV time evolution: $F_{XUV} \propto t^{-1.23}$ (Ribas et al. 2005)
- Energy-limited atmospheric escape: $\dot{M} = \eta \pi R^3 F_{XUV} / (G M K)$
- Jeans thermal escape, ozone column depth (Chapman mechanism)
- Stellar wind dynamic pressure

### Atmospheric Chemistry (`core/atmospheric_chemistry.py`)
- **Photolysis**: $H_2O + h\nu \rightarrow H_2 + \frac{1}{2}O_2$
- **Photolysis**: $CO_2 + h\nu \rightarrow CO + \frac{1}{2}O_2$
- **Biological O2**: $6CO_2 + 6H_2O \rightarrow C_6H_{12}O_6 + 6O_2$
- **Volcanic outgassing**: CO2 + H2O flux from mantle
- **Ozone formation**: Chapman cycle proxy

### Supernova (`simulation/supernova_blast.py`)
- Sedov-Taylor self-similar blast wave: $R(t) = (E/\rho)^{1/5} t^{2/5}$
- Rankine-Hugoniot post-shock temperature
- Phase tracking: Free Expansion → Sedov-Taylor → Snowplow → ISM merge
- Planetary atmospheric stripping and sterilization assessment

### Black Hole (`simulation/black_hole_formation.py`)
- Schwarzschild radius: $R_s = 2GM/c^2$
- Kerr ISCO, ergosphere, photon sphere
- Hawking temperature: $T_H = \hbar c^3 / (8\pi G M k_B)$
- Accretion disk luminosity, tidal disruption (Roche) limit
- Gravitational redshift and time dilation

---

## Star Lifecycle Simulation

Interstellar Medium │ ▼ Giant Molecular Cloud ──────────────────────────────────────────────────────┐ │ │ ▼ │ Nebula (Gas + Dust) │ │ │ ▼ gravity │ Gravitational Collapse │ │ │ ▼ ~1 Myr │ Protostar (KH contraction) │ │ │ ▼ ~10 Myr │ Pre-Main Sequence (Hayashi / Henyey track) │ │ │ ┌────┴──────────────────────────────────┐ │ │ │ │ ▼ M < 0.5 M☉ ▼ 0.5 – 8 M☉ 8 – 20 M☉ ▼ │ > 20 M☉ ▼ Low-Mass MS Solar-Type MS Massive MS Very Massive MS │ │ │ │ ▼ > 100 Gyr ▼ ▼ ▼ White Dwarf ◄──────── Planetary Nebula ◄─ AGB ◄─ HB ◄─ RGB ◄─ Red Supergiant Red Supergiant (direct) (envelope ejected) │ │ ▼ ▼ ┌──────────── Core Collapse Supernova ──┘ Hypernova / GRB │ │ ┌────────┴────────┐ ┌───────────┘ ▼ ▼ ▼ Neutron Star Stellar BH Massive BH (+ Pulsar?) (10 – 40 M☉) (> 40 M☉) │ └──── Supernova Remnant ────► enriches ISM ────► back to nebula ┘

**Star types simulated:** O · B · A · F · G · K · M-dwarf

---

## Planet Formation

Protoplanetary Disk │ ┌────┴────────┐ │ │ ▼ ▼ < 3 AU > 3 AU (Frost Line) Rocky / Gas / Ice Terrestrial Giants │ ▼ Dust → Pebbles → Rocks → Planetesimals → Protoplanet → Planet

### Habitability Criteria (ML learns all of these)

| Parameter | Habitable Range | Source |
|-----------|----------------|--------|
| Equilibrium temperature | 260 – 390 K | Kopparapu et al. 2013 |
| Orbital position | Inside HZ | $r_{HZ} = \sqrt{L/L_\odot} \times [0.95, 1.67]$ AU |
| Water fraction | > 5% surface | |
| Atmosphere pressure | 10 – 300 kPa | |
| Magnetic field | > 5 µT | |
| Planet mass | 0.5 – 5.0 M⊕ | |
| O2 fraction | > 10% | |
| Ozone column | > 150 DU | |
| Atmospheric stability | erosion < 10⁵ kg/s | |

---

## Real Data Sources

| Source | Data | How Used |
|--------|------|---------|
| **NASA Exoplanet Archive** | 5,000+ confirmed exoplanets — mass, radius, temperature, orbital period | Train habitability classifier + PINN |
| **ESA Gaia DR3** | 1.8 billion stars — temperature, luminosity, radius, metallicity, age | Stellar population statistics |
| **JWST / Hubble MAST** | Transmission spectra — H2O, CO2, CH4, O3 absorption | Atmospheric composition training |

> All data is **cached locally** in `outputs/data_cache/` after first download.
> If internet is unavailable, scientifically accurate **synthetic fallback datasets** are used automatically.

---

## Getting Started

### Prerequisites

Python 3.10+ Windows / Linux / Mac NVIDIA GPU (optional — CUDA auto-detected, falls back to CPU) Internet connection (for first-run data download — optional)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/artificial-planets.git
cd artificial-planets

# 2. Create virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```plaintext

### Run

```plaintextbash
python main.py
```plaintext

Two things happen automatically:
1. **Browser opens** at `http://localhost:8050` — full 9-tab Dash dashboard
2. **Three.js file opens** at `outputs/threejs/artificial_planets_3d.html` — live 3D scene

### Verify paths (optional)

```bash
python utils/config.py
```plaintext

Prints all resolved output paths so you can confirm everything points to your project folder.

---

## Pipeline Steps

STEP 1 → Generate stellar + planetary datasets (500 stars, 1500 planets) STEP 2 → Train PINN (habitability with physics constraints) STEP 3 → Train VAE + Diffusion Model (planet generation) STEP 4 → Generate N artificial planets (VAE + Diffusion blended) STEP 5 → Simulate star lifecycles (G-type, B-type, M-dwarf) STEP 6 → Simulate planet evolution over millions of years (Neural ODE) STEP 7 → RL orbital stability optimization STEP 8 → Temporal Graph Network (multi-planet dynamics) STEP 9 → 3D visualizations (Plotly space scene + lifecycle diagrams) STEP 10 → 2D maps + real-time charts (cross-sections, dashboards) STEP 11 → Fetch NASA / ESA Gaia / JWST real data STEP 12 → Radiation modeling (UV, XUV, ozone, atmospheric erosion) STEP 13 → Atmospheric chemistry evolution (photolysis, biology, volcanism) STEP 14 → Supernova blast wave simulation (Sedov-Taylor) STEP 15 → Black hole formation + physics summary STEP 16 → Advanced visualizations (gravity well, temp map, velocity field, evolution tree, Three.js export, JWST spectra)

---

## Output Files

All files saved to `outputs/` — auto-created inside your project folder.

### Interactive HTML Charts (`outputs/charts/`)

| File | Description |
|------|-------------|
| `space_3d.html` | Plotly 3D solar system — nebula, stars, planets, orbits |
| `star_lifecycle_3d_*.html` | 3D HR-evolution diagram per star type |
| `lifecycle_*.html` | Luminosity / Temperature / Radius vs age curves |
| `habitability_dashboard.html` | 9-panel planet habitability analysis |
| `planet_evolution_*.html` | All planet features evolving over time |
| `disk_profile.html` | Protoplanetary disk density + temperature profiles |
| `rl_rewards.html` | RL orbital optimizer reward history |
| `gravity_well_3d.html` | 3D gravitational well surface (Schwarzschild embedding) |
| `temperature_map.html` | 2D disk temperature heat map |
| `orbital_velocity_field.html` | Keplerian orbital velocity vector field |
| `star_evolution_tree_interactive.html` | Interactive stellar evolution tree |
| `jwst_spectrum_*.html` | JWST-style transmission spectra per planet |
| `atm_chemistry_*.html` | Atmospheric chemistry evolution over Gyr |

### Static Images (`outputs/charts/`)

| File | Description |
|------|-------------|
| `planet_map_*.png` | 2D planet cross-section with all internal layers labelled |
| `star_structure_*.png` | 2D star internal structure diagram |
| `habitable_zone_diagram.png` | HZ widths across all 7 star types |
| `star_evolution_tree.png` | Full static stellar evolution tree |

### Three.js Scene (`outputs/threejs/`)

| File | Description |
|------|-------------|
| `artificial_planets_3d.html` | Self-contained 3D scene — works offline in any browser |

### Data (`outputs/data_cache/`)

| File | Description |
|------|-------------|
| `nasa_exoplanets.csv` | Real NASA confirmed exoplanet data |
| `gaia_stars.csv` | Real ESA Gaia DR3 stellar parameters |
| `jwst_atmospheres.csv` | JWST transmission spectroscopy data |
| `stars.csv` | Generated synthetic stellar dataset |
| `planets.csv` | Generated synthetic planetary dataset |

### Models (`outputs/models_saved/`)

| File | Description |
|------|-------------|
| `pinn.pt` | Trained PINN weights |

### Logs (`outputs/logs/`)

Full timestamped logs for every module — `Main.log`, `PINN.log`, `VAE.log`, etc.

---

## Dependencies

numpy scipy matplotlib pandas astropy sympy torch torchdiffeq scikit-learn tqdm plotly dash dash-bootstrap-components kaleido imageio networkx pyvista vtk requests astroquery numba trimesh

```plaintextbash
pip install -r requirements.txt
```plaintext

---

## Scientific References

| Paper | Used For |
|-------|---------|
| Kopparapu et al. (2013) — *Habitable Zones Around Main-Sequence Stars* | HZ boundaries |
| Hayashi (1981) — *Structure of the Solar Nebula* | Disk surface density + temperature |
| Ribas et al. (2005) — *Evolution of the Solar Activity* | XUV flux decay with age |
| Watson et al. (1981) — *Dynamics of a Rapidly Escaping Atmosphere* | Energy-limited escape |
| Sedov (1959) — *Similarity and Dimensional Methods in Mechanics* | Supernova blast wave |
| Raissi et al. (2019) — *Physics-Informed Neural Networks* | PINN architecture |
| Chen et al. (2018) — *Neural Ordinary Differential Equations* | Planet evolution |
| Ho et al. (2020) — *Denoising Diffusion Probabilistic Models* | Planet generation |
| Kingma & Welling (2013) — *Auto-Encoding Variational Bayes* | VAE architecture |
| Rossi et al. (2020) — *Temporal Graph Networks* | Multi-planet dynamics |
| Iben (1967) — *Stellar Evolution Within and Off the Main Sequence* | Star lifecycle stages |

---

## Roadmap

- [ ] Ingest live NASA Exoplanet Archive updates automatically
- [ ] Multi-star (binary / trinary) system generation
- [ ] Moon generation around gas giants
- [ ] Plate tectonics and geological activity simulation
- [ ] Full photochemical atmospheric model (100+ reactions)
- [ ] Train on Kepler + TESS mission light curves
- [ ] Export planets as 3D `.glb` / `.obj` mesh files
- [ ] Blender integration for photorealistic rendering
- [ ] VR/AR visualization mode (WebXR)
- [ ] HPC / GPU cluster support for large-scale N-body simulations
- [ ] Galaxy-scale star formation simulation
- [ ] Galactic habitable zone modeling
- [ ] Web deployment (Heroku / AWS)

---

## Author

**Arnav**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- Email: syslee320@gmail.com

---

## License

MIT License — Copyright (c) 2026 Arnav

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

---

## .gitignore

```gitignore
# Virtual environment
.venv/
venv/
env/

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd

# Model weights
outputs/models_saved/*.pt
outputs/models_saved/*.pth

# Generated charts (large files)
outputs/charts/*.html
outputs/charts/*.png

# Cached real data
outputs/data_cache/

# Three.js generated scene
outputs/threejs/

# Logs
outputs/logs/

# OS files
.DS_Store
Thumbs.db

# IDE
.vscode/settings.json
.idea/

# Jupyter
*.ipynb_checkpoints
```plaintext

---

<div align="center">

**If this project interests you, please give it a star!**

*"The cosmos is within us. We are made of star-stuff."*
— Carl Sagan

</div>
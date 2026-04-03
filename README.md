# 🌌 Artificial Planets — Scientific ML Simulation

> A fully scientific, physics-informed machine learning system that generates artificial planets,
> simulates complete star lifecycles, and evaluates planetary habitability using
> state-of-the-art deep learning models.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=for-the-badge&logo=pytorch)
![Plotly](https://img.shields.io/badge/Plotly-5.14+-purple?style=for-the-badge&logo=plotly)
![Dash](https://img.shields.io/badge/Dash-2.10+-cyan?style=for-the-badge&logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

## 🎯 Project Overview

**Artificial Planets** is a purely scientific simulation and machine learning project
that combines astrophysics, planetary science, and deep learning to:

- 🌠 Simulate the **birth, life, and death of stars** — from nebula collapse to supernova/black hole
- 🪐 Generate **artificial planets** that could support life using generative AI models
- 🧠 Predict **habitability scores** using Physics-Informed Neural Networks (PINNs)
- 🔭 Help identify candidate planets in space using learned physical constraints
- 📊 Visualize everything in an **interactive 3D + 2D live dashboard**

---

## 🖥️ Live Dashboard Preview

After running `python main.py`, your browser opens at `http://localhost:8050` with 9 tabs:

| Tab | Content |
|-----|---------|
| **3D Space Scene** | Interactive nebula, stars, orbiting planets, habitable zone ring |
| **Star Birth → Death** | Animated 3D HR-diagram — press Play to watch full lifecycle |
| **Artificial Planets** | 3D textured globe for each AI-generated planet |
| **Planet Maps (2D)** | Cross-section diagrams showing inner core → atmosphere |
| **Star Structure (2D)** | Internal structure of each star type |
| **Habitability Analysis** | 9-panel dashboard — scores, temp, water, O2, magnetic field |
| **Planet Evolution** | How each planet changes over millions of years |
| **Disk + RL Rewards** | Protoplanetary disk profiles + RL orbital optimization |
| **Habitable Zones** | HZ comparison across all 7 star types |

---

## 🏗️ Architecture
ArtificialPlanets/ ├── main.py # Entry point — runs full pipeline ├── requirements.txt │ ├── utils/ │ ├── config.py # All constants, paths, hyperparameters │ └── logger.py # UTF-8 safe logger │ ├── data/ │ └── dataset_generator.py # Synthetic stellar + planetary datasets │ ├── core/ # Physics Engine │ ├── gravity.py # Newtonian N-body + orbital mechanics │ ├── thermodynamics.py # Stefan-Boltzmann, Planck, greenhouse effect │ └── fluid_dynamics.py # Protoplanetary disk, atmospheric dynamics │ ├── models/ # All ML/DL Models │ ├── pinn.py # Physics-Informed Neural Network │ ├── vae.py # Variational Autoencoder │ ├── diffusion.py # Diffusion Model (DDPM) │ ├── neural_ode.py # Neural ODE (planet evolution) │ ├── rl_orbital.py # Reinforcement Learning (PPO-style) │ └── temporal_graph.py # Temporal Graph Network │ ├── simulation/ │ ├── star_lifecycle.py # Full star birth → death simulator │ └── planet_evolution.py # Planet evolution over millions of years │ ├── visualization/ │ ├── space_3d.py # 3D space scene renderer │ ├── charts_realtime.py # Real-time Plotly charts │ ├── planet_2d_map.py # 2D planet + star cross-sections │ └── dashboard.py # Full Dash live dashboard │ └── outputs/ ├── charts/ # All saved HTML + PNG charts ├── models_saved/ # Saved model weights └── logs/ # Run logs

---

## 🧠 ML Models Used

| Model | Purpose | Framework |
|-------|---------|-----------|
| **Physics-Informed Neural Network (PINN)** | Predict habitability with physical constraints | PyTorch |
| **Variational Autoencoder (VAE)** | Generate diverse planet configurations | PyTorch |
| **Diffusion Model (DDPM)** | Generate planet structures via denoising | PyTorch |
| **Neural ODE** | Simulate planet evolution over millions of years | torchdiffeq |
| **Reinforcement Learning (PPO-style)** | Optimize orbital stability | PyTorch |
| **Temporal Graph Network (TGN)** | Model multi-planet gravitational dynamics | PyTorch |

---

## ⚛️ Physics Engine

### Gravity (`core/gravity.py`)
- **N-body Leapfrog integration** — energy-conserving orbital simulation
- Circular orbital velocity: $v = \sqrt{GM/r}$
- Roche limit, Hill sphere calculations

### Thermodynamics (`core/thermodynamics.py`)
- **Stefan-Boltzmann** luminosity: $L = 4\pi R^2 \sigma T^4$
- **Planck blackbody** spectrum
- Kelvin-Helmholtz + nuclear timescales
- Greenhouse effect forcing

### Fluid Dynamics (`core/fluid_dynamics.py`)
- **Protoplanetary disk** surface density: $\Sigma(r) = \Sigma_0 (r/r_0)^{-p}$
- Disk temperature profile, sound speed, scale height
- Shakura-Sunyaev α-disk accretion
- Atmospheric scale height, convection criterion

---

## 🌠 Star Lifecycle Simulation

Each star is simulated through all stages:

Nebula └─► Protostar (Kelvin-Helmholtz contraction) └─► Pre-Main-Sequence (Hayashi track) └─► Main Sequence (H → He fusion, hydrostatic equilibrium) └─► Red Giant / Supergiant ├─► [M < 8 M☉] Planetary Nebula → White Dwarf ├─► [8-20 M☉] Core Collapse Supernova → Neutron Star └─► [> 20 M☉] Hypernova → Black Hole

**Star types simulated:** O, B, A, F, G, K, M-dwarf

---

## 🪐 Planet Formation & Habitability

### Formation (Protoplanetary Disk Theory)
- Inner disk (< 3 AU) → **Rocky / Terrestrial planets**
- Outer disk (> 3 AU) → **Gas / Ice giants**
- Frost line at 3 AU separates compositions

### Habitability Criteria (ML learns all of these)
| Factor | Habitable Range |
|--------|----------------|
| Temperature | 260 K — 390 K |
| Orbital position | Inside Habitable Zone |
| Water fraction | > 5% |
| Atmosphere pressure | 10 — 300 kPa |
| Magnetic field | > 5 µT |
| Planet mass | 0.5 — 5.0 M⊕ |
| O₂ fraction | > 10% |

### Habitable Zone
$$r_{HZ} = \sqrt{\frac{L}{L_\odot}} \times [0.95,\ 1.67]\ \text{AU}$$

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Windows / Linux / Mac
- GPU optional (CUDA supported)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/artificial-planets.git

# Navigate to project
cd artificial-planets

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```plaintext

### Run

```plaintextbash
python main.py
```plaintext

> Browser opens automatically at **http://localhost:8050**

---

## 📦 Dependencies

numpy scipy matplotlib plotly dash torch torchdiffeq scikit-learn pandas tqdm networkx astropy kaleido imageio

Install all with:
```plaintextbash
pip install -r requirements.txt
```plaintext

---

## 📁 Output Files

All outputs are saved to `outputs/`:

| File | Description |
|------|-------------|
| `charts/space_3d.html` | 3D interactive solar system |
| `charts/star_lifecycle_3d_*.html` | 3D HR-evolution diagrams |
| `charts/lifecycle_*.html` | L/T/R vs age curves |
| `charts/habitability_dashboard.html` | Full habitability analysis |
| `charts/planet_evolution_*.html` | Planet feature evolution |
| `charts/disk_profile.html` | Protoplanetary disk profiles |
| `charts/rl_rewards.html` | RL orbital optimizer history |
| `charts/planet_map_*.png` | 2D planet cross-sections |
| `charts/star_structure_*.png` | 2D star internal diagrams |
| `charts/habitable_zone_diagram.png` | HZ comparison chart |
| `charts/stars.csv` | Generated stellar dataset |
| `charts/planets.csv` | Generated planetary dataset |
| `logs/Main.log` | Full simulation log |

---

## 🔬 Scientific References

- **Habitable Zone:** Kopparapu et al. (2013) — *Habitable Zones Around Main-Sequence Stars*
- **Protoplanetary Disks:** Hayashi (1981) — *Structure of the Solar Nebula*
- **Stellar Evolution:** Iben (1967) — *Stellar Evolution Within and Off the Main Sequence*
- **Mass-Luminosity:** Salaris & Cassisi (2005) — *Evolution of Stars and Stellar Populations*
- **PINNs:** Raissi et al. (2019) — *Physics-informed neural networks*
- **Neural ODEs:** Chen et al. (2018) — *Neural Ordinary Differential Equations*
- **DDPM:** Ho et al. (2020) — *Denoising Diffusion Probabilistic Models*
- **VAE:** Kingma & Welling (2013) — *Auto-Encoding Variational Bayes*
- **TGN:** Rossi et al. (2020) — *Temporal Graph Networks*

---

## 🗺️ Roadmap

- [ ] Add real NASA exoplanet data (NASA Exoplanet Archive API)
- [ ] Expand to multi-star (binary/trinary) systems
- [ ] Add moon generation around gas giants
- [ ] Improve atmospheric chemistry model (photosynthesis proxy)
- [ ] Add geological activity simulation (plate tectonics)
- [ ] Train on real Kepler/TESS mission data
- [ ] Export planets as 3D `.obj` / `.glb` files
- [ ] Add VR/AR visualization mode

---

## 👤 Author

**Arnav**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- Email: syslee320@gmail.com

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

MIT License

Copyright (c) 2026 Arnav

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

---

## ⭐ If you find this project interesting, please give it a star!

> *"The universe is under no obligation to make sense to you."* — Neil deGrasse Tyson
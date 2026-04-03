## 📄 `core/fluid_dynamics.py`

"""
Fluid dynamics for protoplanetary disk and planetary atmospheres.
Uses simplified Navier-Stokes and disk accretion models.
"""
import numpy as np
from utils.config import G, M_SUN, AU


def disk_surface_density(r_AU: np.ndarray, sigma0=1700.0, r0=1.0, p=1.5) -> np.ndarray:
    """
    Protoplanetary disk surface density profile Σ(r).
    Σ(r) = Σ₀ (r/r₀)^-p   [kg/m²]
    """
    return sigma0 * (r_AU / r0) ** (-p)


def disk_temperature(r_AU: np.ndarray, T0=280.0, q=0.5) -> np.ndarray:
    """Disk midplane temperature profile T(r) = T₀ (r/1AU)^-q."""
    return T0 * (r_AU) ** (-q)


def sound_speed(temp_K: np.ndarray, mu=2.3, gamma=1.4) -> np.ndarray:
    """Isothermal sound speed cs = sqrt(k_B T / μ m_H)."""
    m_H = 1.67e-27
    return np.sqrt(1.38e-23 * temp_K / (mu * m_H))


def disk_scale_height(r_AU: np.ndarray, temp_K: np.ndarray,
                       star_mass_solar=1.0) -> np.ndarray:
    """Scale height H = cs / Ω_K."""
    r_m   = r_AU * AU
    M     = star_mass_solar * M_SUN
    Omega = np.sqrt(G * M / r_m**3)
    cs    = sound_speed(temp_K)
    return cs / Omega   # meters


def viscous_accretion_rate(alpha=1e-3, sigma=500.0,
                            cs=1000.0, H=1e11) -> float:
    """Shakura-Sunyaev α-disk accretion rate (kg/s)."""
    nu = alpha * cs * H   # kinematic viscosity
    return 3 * np.pi * nu * sigma


def atmospheric_scale_height(temp_K: float, g_surface: float,
                              mu=0.029) -> float:
    """Atmospheric scale height H_atm = R_gas T / (μ g)."""
    R_gas = 8.314
    return R_gas * temp_K / (mu * g_surface)


def convection_criterion(temp_grad: float, adiabatic_grad: float) -> str:
    """Schwarzschild convection criterion."""
    return "Convective" if temp_grad > adiabatic_grad else "Radiative"


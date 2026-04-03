## 📄 `core/thermodynamics.py`

"""
Stellar and planetary thermodynamics.
"""
import numpy as np
from utils.config import SIGMA, K_B, G, M_SUN, R_SUN


def stefan_boltzmann_luminosity(radius_m: float, temp_K: float) -> float:
    """L = 4π R² σ T⁴"""
    return 4 * np.pi * radius_m**2 * SIGMA * temp_K**4


def planck_spectrum(wavelengths_nm: np.ndarray, temp_K: float) -> np.ndarray:
    """Planck blackbody spectral radiance B_λ(T)."""
    h = 6.626e-34
    c = 3e8
    lam = wavelengths_nm * 1e-9
    exponent = (h * c) / (lam * K_B * temp_K)
    B = (2 * h * c**2 / lam**5) / (np.exp(exponent) - 1)
    return B


def greenhouse_factor(co2_frac: float, h2o_frac: float) -> float:
    """
    Simplified greenhouse warming factor.
    Returns temperature multiplier above blackbody eq. temp.
    """
    forcing = 5.35 * np.log(co2_frac / 280e-6 + 1) + h2o_frac * 50
    delta_T = forcing * 0.8   # climate sensitivity ~0.8 K/W/m²
    return delta_T


def stellar_core_temp(mass_solar: float) -> float:
    """Approximate stellar core temperature for nuclear fusion."""
    return 1.5e7 * mass_solar ** 0.6   # K


def kelvin_helmholtz_time(mass_solar: float, radius_solar: float,
                           luminosity_solar: float) -> float:
    """Kelvin-Helmholtz contraction timescale (years)."""
    M = mass_solar * M_SUN
    R = radius_solar * R_SUN
    L = luminosity_solar * 3.828e26
    E_grav = G * M**2 / R
    t_sec  = E_grav / L
    return t_sec / 3.156e7   # → years


def nuclear_timescale(mass_solar: float, luminosity_solar: float) -> float:
    """Nuclear burning timescale (years)."""
    eta = 0.007   # H → He efficiency
    c2  = (3e8)**2
    M   = mass_solar * M_SUN * 0.1   # ~10% H available
    L   = luminosity_solar * 3.828e26
    return eta * M * c2 / L / 3.156e7

def atmospheric_scale_height(temp_K: float, g_surface: float,
                              mu: float = 0.029) -> float:
    """
    Atmospheric scale height H = R_gas * T / (mu * g)
    
    Parameters:
        temp_K    : Surface temperature in Kelvin
        g_surface : Surface gravity (m/s²)
        mu        : Mean molar mass of atmosphere (kg/mol), default air = 0.029
    
    Returns:
        Scale height in meters
    """
    R_gas = 8.314  # J/(mol·K)
    return R_gas * temp_K / (mu * g_surface)
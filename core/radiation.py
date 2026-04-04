"""
Radiation modeling for planetary atmospheres.
Includes:
- UV/XUV stellar flux and atmospheric erosion
- Stellar wind pressure
- Radiation pressure on dust
- Photoionization rates
- Ozone layer modeling
"""
import numpy as np
from utils.config import (AU, L_SUN, UV_FLUX_SUN, XUV_SUN,
                           G, M_EARTH, R_EARTH, K_B)
from utils.logger import get_logger

log = get_logger("Radiation")


def stellar_flux(luminosity_solar: float, orbit_AU: float) -> float:
    """
    Total stellar flux at orbital distance.
    F = L / (4 pi d^2)   [W/m^2]
    """
    d = orbit_AU * AU
    return luminosity_solar * L_SUN / (4 * np.pi * d ** 2)


def uv_flux(luminosity_solar: float, orbit_AU: float,
            star_temp_K: float = 5778) -> float:
    """
    Approximate UV flux (200-400nm) at orbital distance.
    Scales with T^4 relative to solar.
    """
    total = stellar_flux(luminosity_solar, orbit_AU)
    # UV fraction increases steeply with temperature
    uv_frac = (star_temp_K / 5778) ** 3 * 0.08
    return total * np.clip(uv_frac, 0.001, 0.5)


def xuv_flux(luminosity_solar: float, orbit_AU: float,
             star_age_gyr: float = 4.6) -> float:
    """
    XUV (X-ray + EUV) flux — important for atmospheric erosion.
    XUV decays with stellar age: F_XUV ~ t^-1.23 (Ribas et al. 2005)
    """
    f_total = stellar_flux(luminosity_solar, orbit_AU)
    age_factor = max(star_age_gyr, 0.1) ** (-1.23)
    return f_total * XUV_SUN * age_factor * 100


def jeans_escape_rate(temp_K: float, mass_planet_earth: float,
                      radius_planet_earth: float,
                      molecule_mass_kg: float = 2.0 * 1.67e-27) -> float:
    """
    Jeans thermal escape flux (particles/m^2/s).
    For hydrogen: molecule_mass = 2 * m_H
    For water:    molecule_mass = 18 * m_H
    """
    M   = mass_planet_earth * M_EARTH
    R   = radius_planet_earth * R_EARTH
    g   = G * M / R ** 2
    H   = K_B * temp_K / (molecule_mass_kg * g)    # scale height
    v_e = np.sqrt(2 * G * M / R)                    # escape velocity
    v_t = np.sqrt(2 * K_B * temp_K / molecule_mass_kg)   # thermal velocity
    lam = (v_e / v_t) ** 2                           # Jeans parameter

    if lam > 50:
        return 0.0    # atmosphere is stable — no Jeans escape

    flux = (1e20 / (np.sqrt(np.pi))) * v_t * (1 + lam) * np.exp(-lam)
    return flux


def atmospheric_erosion_rate(xuv_W_m2: float, mass_planet_earth: float,
                              radius_planet_earth: float,
                              efficiency: float = 0.15) -> float:
    """
    EUV-driven atmospheric mass loss rate (kg/s).
    Based on energy-limited escape (Watson et al. 1981).
    M_dot = eta * pi * R^3 * F_XUV / (G * M * K)
    """
    M   = mass_planet_earth * M_EARTH
    R   = radius_planet_earth * R_EARTH
    K   = 1.0   # correction factor
    return efficiency * np.pi * R ** 3 * xuv_W_m2 / (G * M * K)


def ozone_column_depth(o2_fraction: float, atm_pressure_Pa: float,
                        uv_W_m2: float) -> float:
    """
    Simplified ozone column (Dobson Units).
    Ozone forms from O2 photolysis by UV.
    """
    if o2_fraction < 0.01 or atm_pressure_Pa < 1000:
        return 0.0
    # Chapman mechanism proxy
    o3_column = 300 * (o2_fraction / 0.21) ** 0.6 * (atm_pressure_Pa / 101325) ** 0.4
    # UV destroys ozone
    uv_destruction = np.log1p(uv_W_m2 / 10) * 30
    return max(0, o3_column - uv_destruction)


def stellar_wind_pressure(orbit_AU: float, star_mass_solar: float = 1.0,
                           star_age_gyr: float = 4.6) -> float:
    """
    Dynamic pressure from stellar wind (Pa).
    P_wind = 0.5 * rho_wind * v_wind^2
    """
    # Mass loss rate scales with stellar mass and age
    mdot_sun = 2e9        # kg/s (solar wind mass loss)
    mdot     = mdot_sun * star_mass_solar ** 1.3 * max(star_age_gyr, 0.1) ** (-0.5)
    v_wind   = 4e5        # ~400 km/s typical solar wind
    d        = orbit_AU * AU
    rho_wind = mdot / (4 * np.pi * d ** 2 * v_wind)
    return 0.5 * rho_wind * v_wind ** 2


def radiation_model_planet(planet: dict, star: dict) -> dict:
    """
    Full radiation budget for a planet.
    Returns dict of all radiation quantities.
    """
    orbit  = planet.get("orbit_AU", 1.0)
    mass   = planet.get("mass_earth", 1.0)
    radius = planet.get("radius_earth", 1.0)
    o2     = planet.get("O2_frac", 0.21)
    atm_p  = planet.get("atm_pressure_kPa", 101) * 1e3

    lum    = star.get("luminosity_solar", 1.0)
    temp_s = star.get("surface_temp_K", 5778)
    age    = star.get("age_gyr", 4.6)
    m_star = star.get("mass_solar", 1.0)

    flux    = stellar_flux(lum, orbit)
    uv      = uv_flux(lum, orbit, temp_s)
    xuv     = xuv_flux(lum, orbit, age)
    erosion = atmospheric_erosion_rate(xuv, mass, radius)
    wind_p  = stellar_wind_pressure(orbit, m_star, age)
    jeans   = jeans_escape_rate(planet.get("eq_temp_K", 288), mass, radius)
    ozone   = ozone_column_depth(o2, atm_p, uv)

    result = {
        "total_flux_W_m2":      round(flux, 2),
        "uv_flux_W_m2":         round(uv, 4),
        "xuv_flux_W_m2":        round(xuv, 6),
        "atm_erosion_kg_s":     round(erosion, 6),
        "stellar_wind_Pa":      round(wind_p, 8),
        "jeans_escape_rate":    round(jeans, 4),
        "ozone_dobson_units":   round(ozone, 1),
        "ozone_protective":     ozone > 150,
        "atm_stable":           erosion < 1e5,
    }
    log.info(f"Radiation model: flux={flux:.1f} W/m2 | "
             f"ozone={ozone:.0f} DU | erosion={erosion:.2e} kg/s")
    return result
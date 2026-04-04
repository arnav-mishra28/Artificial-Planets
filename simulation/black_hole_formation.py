"""
Black hole formation and physics.
Models:
- Schwarzschild black holes (non-rotating)
- Kerr black holes (rotating)
- Hawking radiation
- Accretion disk
- Gravitational lensing
- Tidal forces
"""
import numpy as np
from utils.config import G, C_LIGHT, H_PLANCK, K_B, M_SUN, L_SUN
from utils.logger import get_logger

log = get_logger("BlackHole")


class BlackHole:
    """
    Black hole object with full Kerr/Schwarzschild physics.
    """

    def __init__(self, mass_solar: float, spin: float = 0.5):
        """
        mass_solar : BH mass in solar masses
        spin       : dimensionless spin parameter a* (0=non-rotating, 1=maximal)
        """
        self.mass_kg    = mass_solar * M_SUN
        self.mass_solar = mass_solar
        self.spin       = np.clip(spin, 0.0, 0.998)
        self.age_yr     = 0.0

        log.info(f"Black hole: M={mass_solar:.1f} M-Sun | "
                 f"a*={self.spin:.3f} | "
                 f"R_s={self.schwarzschild_radius_m:.0f} m")

    @property
    def schwarzschild_radius_m(self) -> float:
        """R_s = 2 G M / c^2"""
        return 2 * G * self.mass_kg / C_LIGHT ** 2

    @property
    def ergosphere_radius_m(self) -> float:
        """Ergosphere outer radius (equatorial) for Kerr BH."""
        a = self.spin * G * self.mass_kg / C_LIGHT ** 2
        return G * self.mass_kg / C_LIGHT ** 2 + np.sqrt(
            (G * self.mass_kg / C_LIGHT ** 2) ** 2 - a ** 2
        )

    @property
    def isco_radius_m(self) -> float:
        """
        Innermost Stable Circular Orbit (ISCO).
        For Schwarzschild: 6 GM/c^2 = 3 R_s
        For Kerr (prograde): smaller
        """
        if self.spin < 0.01:
            return 3 * self.schwarzschild_radius_m
        Z1 = 1 + (1 - self.spin**2)**(1/3) * (
             (1 + self.spin)**(1/3) + (1 - self.spin)**(1/3))
        Z2 = np.sqrt(3 * self.spin**2 + Z1**2)
        r_isco = G * self.mass_kg / C_LIGHT**2 * (3 + Z2 - np.sqrt(
            (3 - Z1) * (3 + Z1 + 2*Z2)))
        return r_isco

    def hawking_temperature_K(self) -> float:
        """
        Hawking radiation temperature.
        T_H = hbar c^3 / (8 pi G M k_B)
        Extremely small for stellar-mass BHs.
        """
        hbar = H_PLANCK / (2 * np.pi)
        return hbar * C_LIGHT**3 / (8 * np.pi * G * self.mass_kg * K_B)

    def hawking_luminosity_W(self) -> float:
        """
        Hawking radiation power.
        L ~ hbar c^6 / (15360 pi G^2 M^2)
        """
        hbar = H_PLANCK / (2 * np.pi)
        return hbar * C_LIGHT**6 / (15360 * np.pi * G**2 * self.mass_kg**2)

    def evaporation_time_yr(self) -> float:
        """Time for complete Hawking evaporation."""
        t_s = 5120 * np.pi * G**2 * self.mass_kg**3 / (
              H_PLANCK / (2*np.pi) * C_LIGHT**4)
        return t_s / 3.156e7

    def photon_sphere_radius_m(self) -> float:
        """Radius where photons orbit in circles: 1.5 R_s"""
        return 1.5 * self.schwarzschild_radius_m

    def accretion_disk_luminosity_W(self, mdot_solar_per_yr: float) -> float:
        """
        Accretion disk luminosity.
        L = eta * Mdot * c^2
        eta ~ 0.057 for Schwarzschild, ~0.42 for maximal Kerr
        """
        eta  = 0.057 + 0.363 * self.spin
        mdot = mdot_solar_per_yr * M_SUN / 3.156e7    # kg/s
        return eta * mdot * C_LIGHT**2

    def tidal_force_N(self, distance_m: float, object_mass_kg: float,
                       object_radius_m: float) -> float:
        """
        Tidal (spaghettification) force on an object.
        F_tidal = 2 G M m r / d^3
        """
        return 2 * G * self.mass_kg * object_mass_kg * object_radius_m / distance_m**3

    def roche_limit_m(self, density_object: float = 3000) -> float:
        """
        Roche limit — tidal disruption distance.
        d_R = R_BH * (2 rho_BH / rho_obj)^(1/3)
        """
        bh_density = self.mass_kg / (4/3 * np.pi * self.schwarzschild_radius_m**3)
        return self.schwarzschild_radius_m * (2 * bh_density / density_object)**(1/3)

    def gravitational_redshift(self, r_m: float) -> float:
        """
        Gravitational redshift factor.
        z = 1/sqrt(1 - R_s/r) - 1
        """
        Rs = self.schwarzschild_radius_m
        if r_m <= Rs:
            return float('inf')
        return 1.0 / np.sqrt(1 - Rs / r_m) - 1.0

    def time_dilation_factor(self, r_m: float) -> float:
        """
        Time dilation relative to infinity.
        dt_proper / dt_inf = sqrt(1 - R_s/r)
        """
        Rs = self.schwarzschild_radius_m
        if r_m <= Rs:
            return 0.0
        return np.sqrt(1 - Rs / r_m)

    def summary(self) -> dict:
        return {
            "mass_solar":             self.mass_solar,
            "spin":                   self.spin,
            "schwarzschild_radius_m": self.schwarzschild_radius_m,
            "isco_radius_m":          self.isco_radius_m,
            "ergosphere_radius_m":    self.ergosphere_radius_m,
            "photon_sphere_radius_m": self.photon_sphere_radius_m,
            "hawking_temp_K":         self.hawking_temperature_K(),
            "hawking_lum_W":          self.hawking_luminosity_W(),
            "evaporation_time_yr":    self.evaporation_time_yr(),
            "tidal_disruption_AU":    self.roche_limit_m() / AU,
        }
"""
Supernova shockwave simulation.
Models the Sedov-Taylor blast wave expansion.
Tracks: shockwave radius, velocity, temperature, density over time.
Also models effects on nearby planetary systems.
"""
import numpy as np
from utils.config import M_SUN, AU, PC
from utils.logger import get_logger

log = get_logger("Supernova")


class SupernovaBlast:
    """
    Sedov-Taylor self-similar blast wave model.
    E_SN ~ 10^44 J (1 Bethe = 10^51 erg)
    """

    def __init__(self, star_mass_solar: float, position_pc=(0, 0, 0)):
        self.mass       = star_mass_solar * M_SUN
        self.position   = np.array(position_pc, dtype=float)
        self.E_SN       = 1e44          # J (canonical supernova energy)
        self.rho_ISM    = 1.67e-21      # kg/m^3 (ISM density ~1 cm^-3)
        self.gamma      = 5/3           # adiabatic index
        self.time_yr    = 0.0
        self.history    = []
        self.phase      = "Free Expansion"
        self.ejecta_mass = star_mass_solar * 0.1 * M_SUN

        log.info(f"Supernova initialized: M={star_mass_solar:.1f}M-Sun | "
                 f"E={self.E_SN:.1e} J")

    def shock_radius_m(self, t_yr: float) -> float:
        """
        Sedov-Taylor blast wave radius.
        R(t) = (E / rho)^(1/5) * t^(2/5)
        """
        t_s = t_yr * 3.156e7
        return (self.E_SN / self.rho_ISM) ** 0.2 * t_s ** 0.4

    def shock_velocity_m_s(self, t_yr: float) -> float:
        """Shock velocity dR/dt = 0.4 * R / t"""
        t_s = max(t_yr * 3.156e7, 1.0)
        R   = self.shock_radius_m(t_yr)
        return 0.4 * R / t_s

    def shock_temperature_K(self, t_yr: float) -> float:
        """
        Post-shock temperature from Rankine-Hugoniot jump conditions.
        T = 3/16 * mu * m_H / k_B * v_shock^2
        """
        mu   = 0.6   # mean molecular weight
        m_H  = 1.67e-27
        v    = self.shock_velocity_m_s(t_yr)
        T    = (3 / 16) * mu * m_H * v ** 2 / 1.38e-23
        return T

    def shock_density_kg_m3(self, t_yr: float) -> float:
        """Compressed shell density (4x ISM for strong shock)."""
        return 4.0 * self.rho_ISM

    def luminosity_W(self, t_yr: float) -> float:
        """
        Approximate bolometric luminosity (declining power law).
        Peak at ~10^36 W, decays as t^-1.3
        """
        t_days = t_yr * 365.25
        if t_days < 1:
            return 0.0
        L_peak = 1e36    # ~2.6e9 L_sun at peak
        return L_peak * (t_days / 20) ** (-1.3) if t_days > 20 else L_peak

    def neutron_star_remnant(self):
        """Properties of the neutron star remnant (if M < 20 M_sun)."""
        return {
            "type":            "Neutron Star",
            "mass_solar":      1.4,
            "radius_km":       12,
            "spin_period_ms":  np.random.uniform(1, 1000),
            "B_field_T":       np.random.uniform(1e8, 1e12),
            "is_pulsar":       np.random.random() > 0.3,
        }

    def black_hole_remnant(self):
        """Properties of the black hole remnant (if M > 20 M_sun)."""
        bh_mass = self.mass / M_SUN * 0.25
        r_schwarz = 2 * 6.674e-11 * bh_mass * M_SUN / (3e8) ** 2
        return {
            "type":             "Black Hole",
            "mass_solar":       bh_mass,
            "schwarzschild_m":  r_schwarz,
            "spin_param":       np.random.uniform(0, 0.998),
        }

    def effect_on_planet(self, planet_orbit_AU: float, t_yr: float) -> dict:
        """
        Calculate supernova effects on a planet at given orbital distance.
        """
        R_shock = self.shock_radius_m(t_yr)
        d_planet = planet_orbit_AU * AU

        if R_shock < d_planet:
            return {"reached": False, "note": "Shock not yet reached planet"}

        v_shock = self.shock_velocity_m_s(t_yr)
        T_shock = self.shock_temperature_K(t_yr)
        flux_W  = self.luminosity_W(t_yr) / (4 * np.pi * d_planet ** 2)

        # Atmospheric stripping estimate
        # Impulse approximation: delta_v from shock
        atm_mass_frac_lost = min(1.0, (v_shock / 1.1e4) ** 2 * 0.01)

        return {
            "reached":              True,
            "shock_velocity_km_s":  v_shock / 1e3,
            "shock_temp_K":         T_shock,
            "radiation_flux_W_m2":  flux_W,
            "atm_mass_fraction_lost": atm_mass_frac_lost,
            "potentially_sterilized": flux_W > 1e6,
            "note": (
                "PLANET STERILIZED by radiation" if flux_W > 1e6
                else "Atmosphere partially stripped"
                if atm_mass_frac_lost > 0.5
                else "Moderate irradiation"
            ),
        }

    def simulate(self, max_yr: float = 1e6, steps: int = 100):
        """Simulate full supernova blast evolution."""
        log.info(f"Simulating supernova blast for {max_yr:.0e} years ...")
        times = np.logspace(-3, np.log10(max_yr), steps)

        for t in times:
            R = self.shock_radius_m(t)
            v = self.shock_velocity_m_s(t)
            T = self.shock_temperature_K(t)
            L = self.luminosity_W(t)

            if v > 3e7:
                phase = "Free Expansion"
            elif T > 1e6:
                phase = "Sedov-Taylor (Adiabatic)"
            elif T > 1e4:
                phase = "Snowplow (Radiative)"
            else:
                phase = "Merging with ISM"

            self.history.append({
                "time_yr":          t,
                "radius_AU":        R / AU,
                "radius_pc":        R / PC,
                "velocity_km_s":    v / 1e3,
                "temp_K":           T,
                "luminosity_W":     L,
                "phase":            phase,
            })

        log.info(f"  Final radius: {R/PC:.2f} pc | Phase: {phase}")
        return self.history
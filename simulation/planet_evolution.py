"""
Planet evolution simulator — combines Neural ODE with physics.
Tracks: mass, radius, temperature, water fraction,
        atmosphere, magnetic field over millions of years.
"""
import numpy as np
from utils.config import SIM_STEPS, SIM_DT, G, M_EARTH, R_EARTH
from utils.logger import get_logger
from core.thermodynamics import greenhouse_factor
from core.fluid_dynamics import atmospheric_scale_height

log = get_logger("PlanetEvolution")


class Planet:
    def __init__(self, props: dict):
        """
        props must contain:
          orbit_AU, mass_earth, radius_earth, eq_temp_K,
          water_fraction, atm_pressure_kPa, magnetic_field_uT,
          CO2_frac, N2_frac, O2_frac, star_luminosity_solar
        """
        self.props   = props.copy()
        self.history = [props.copy()]
        self.age_yr  = 0.0

    def _surface_gravity(self):
        m = self.props["mass_earth"] * M_EARTH
        r = self.props["radius_earth"] * R_EARTH
        return G * m / r**2

    def _greenhouse_temp(self):
        base = self.props["eq_temp_K"]
        dT   = greenhouse_factor(
            self.props.get("CO2_frac", 0.0004),
            self.props.get("water_fraction", 0.3) * 0.01
        )
        return base + dT

    def _habitability_score(self):
        temp     = self._greenhouse_temp()
        water    = self.props["water_fraction"]
        pressure = self.props["atm_pressure_kPa"]
        mag      = self.props["magnetic_field_uT"]
        mass     = self.props["mass_earth"]
        orbit    = self.props["orbit_AU"]
        lum      = self.props.get("star_luminosity_solar", 1.0)
        hz_in    = 0.95 * lum**0.5
        hz_out   = 1.67 * lum**0.5
        in_hz    = hz_in <= orbit <= hz_out

        s = 0.0
        if in_hz:              s += 0.25
        if 260 < temp < 390:   s += 0.20
        if water > 0.05:       s += 0.15
        if 10 < pressure < 300: s += 0.10
        if mag > 5:            s += 0.05
        if 0.5 < mass < 5.0:   s += 0.10
        if self.props.get("O2_frac", 0) > 0.1: s += 0.15
        return round(min(s, 1.0), 3)

    def step(self, dt_yr: float, star_luminosity_change: float = 0.0):
        """Evolve planet by one time step (dt_yr years)."""
        p = self.props

        # ── Atmospheric escape (Jeans escape proxy) ──────────────
        g = self._surface_gravity()
        v_esc = np.sqrt(2 * g * p["radius_earth"] * R_EARTH)
        escape_rate = max(0, (1000 / v_esc) * 1e-12)
        p["atm_pressure_kPa"] = max(0, p["atm_pressure_kPa"] - escape_rate * dt_yr)

        # ── Stellar irradiation change ────────────────────────────
        p["star_luminosity_solar"] = p.get("star_luminosity_solar", 1.0) + star_luminosity_change
        lum_W = p["star_luminosity_solar"] * 3.828e26
        orbit_m = p["orbit_AU"] * 1.496e11
        p["eq_temp_K"] = ((lum_W * 0.7) / (16 * np.pi * 5.67e-8 * orbit_m**2)) ** 0.25

        # ── Geologic / magnetic field decay ──────────────────────
        p["magnetic_field_uT"] = max(0, p["magnetic_field_uT"] - 0.001 * dt_yr / 1e6)

        # ── Water cycle ───────────────────────────────────────────
        temp = self._greenhouse_temp()
        if temp > 647:    # above critical point — water vaporises
            p["water_fraction"] = max(0, p["water_fraction"] - 0.01)
        elif temp < 200:  # frozen
            p["water_fraction"] = max(0, p["water_fraction"] - 0.001)

        # ── Atmospheric chemistry (simple O2 buildup proxy) ───────
        if p["water_fraction"] > 0.1 and temp < 370:
            p["O2_frac"] = min(0.21, p.get("O2_frac", 0) + 5e-9 * dt_yr)

        self.age_yr += dt_yr
        snap = p.copy()
        snap["age_yr"]            = self.age_yr
        snap["surface_temp_K"]    = temp
        snap["habitability_score"] = self._habitability_score()
        snap["surface_gravity"]   = round(g, 3)
        self.history.append(snap)

    def evolve(self, steps=SIM_STEPS, dt=SIM_DT, lum_increase_per_step=1e-7):
        log.info(f"Evolving planet for {steps} steps × {dt:.0e} yr …")
        for _ in range(steps):
            self.step(dt, lum_increase_per_step)
        log.info(f"Evolution complete. Final score: {self.history[-1]['habitability_score']}")
        return self.history
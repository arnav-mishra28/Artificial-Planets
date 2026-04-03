"""
Full stellar lifecycle simulation:
  Nebula → Protostar → Main Sequence → (Red Giant / Supergiant)
        → White Dwarf / Neutron Star / Black Hole
"""
import numpy as np
from utils.config import (M_SUN, L_SUN, SIGMA, R_SUN,
                           STAR_TYPES, G, YEAR)
from utils.logger import get_logger
from core.thermodynamics import (stellar_core_temp, kelvin_helmholtz_time,
                                  nuclear_timescale, stefan_boltzmann_luminosity)

log = get_logger("StarLifecycle")


LIFECYCLE_STAGES = [
    "Nebula", "Protostar", "Pre-Main-Sequence",
    "Main Sequence", "Subgiant", "Red Giant",
    "Horizontal Branch", "AGB",
    "Planetary Nebula / Supernova",
    "White Dwarf / Neutron Star / Black Hole"
]


class Star:
    def __init__(self, mass_solar: float, star_type: str = "G-type"):
        self.mass_solar   = mass_solar
        self.star_type    = star_type
        self.age_yr       = 0.0
        self.stage        = "Nebula"
        self.stage_idx    = 0
        self.history      = []

        info = STAR_TYPES.get(star_type, STAR_TYPES["G-type"])
        self.lifetime_yr  = info["lifetime_gyr"] * 1e9
        self.temp_K       = np.mean(info["temp_range"])
        self.luminosity   = self._initial_luminosity()
        self.radius_solar = self._initial_radius()
        self.mass_kg      = mass_solar * M_SUN

    def _initial_luminosity(self):
        m = self.mass_solar
        if m < 0.43:     return 0.23 * m**2.3
        elif m < 2.0:    return m**4
        else:            return 1.4 * m**3.5

    def _initial_radius(self):
        return self.mass_solar ** 0.8

    def _record(self, extra=None):
        state = {
            "age_yr":        self.age_yr,
            "stage":         self.stage,
            "mass_solar":    self.mass_solar,
            "luminosity":    self.luminosity,
            "temp_K":        self.temp_K,
            "radius_solar":  self.radius_solar,
        }
        if extra:
            state.update(extra)
        self.history.append(state)
        return state

    # ── Stage transitions ─────────────────────────────────────────
    def nebula_stage(self):
        """Molecular cloud collapse under self-gravity."""
        log.info(f"[{self.star_type}] Stage: Nebula")
        self.stage = "Nebula"
        t_ff = np.sqrt(3 * np.pi / (32 * G * 1e-18))   # free-fall ~1e6 yr
        self.age_yr += t_ff / YEAR
        self.temp_K  = 10   # cold cloud
        self.luminosity = 0.0
        self._record({"note": "Molecular cloud free-fall collapse"})

    def protostar_stage(self):
        """Protostar — Kelvin-Helmholtz contraction."""
        log.info(f"[{self.star_type}] Stage: Protostar")
        self.stage = "Protostar"
        t_kh = kelvin_helmholtz_time(self.mass_solar, self.radius_solar * 10,
                                      self.luminosity or 0.001)
        self.age_yr   += min(t_kh, 1e7)
        self.temp_K    = stellar_core_temp(self.mass_solar) * 0.01
        self.radius_solar *= 10
        self.luminosity   = self.mass_solar ** 2
        self._record({"note": "KH contraction, disk forming"})

    def pre_main_sequence(self):
        """Hayashi track / Henyey track — core heats to fusion."""
        log.info(f"[{self.star_type}] Stage: Pre-Main-Sequence")
        self.stage = "Pre-Main-Sequence"
        self.age_yr    += 5e7
        self.temp_K     = stellar_core_temp(self.mass_solar) * 0.5
        self.radius_solar *= 0.5
        self.luminosity  = self._initial_luminosity() * 2
        self._record({"note": "Core contracting, T → 1.5×10⁷ K for fusion"})

    def main_sequence(self):
        """Main sequence — H fusion, hydrostatic equilibrium."""
        log.info(f"[{self.star_type}] Stage: Main Sequence")
        self.stage    = "Main Sequence"
        t_nuc = nuclear_timescale(self.mass_solar, self.luminosity)
        n_snapshots = 10
        for i in range(n_snapshots):
            self.age_yr   += t_nuc / n_snapshots
            # Gradual luminosity increase (Sun-like ~ 10% per Gyr)
            self.luminosity *= (1 + 0.07 / n_snapshots)
            self.temp_K     = np.mean(STAR_TYPES[self.star_type]["temp_range"])
            self.radius_solar = self._initial_radius() * (1 + 0.1 * i / n_snapshots)
            self._record({"note": f"Main sequence snap {i+1}/{n_snapshots}"})

    def red_giant(self):
        """Core H exhausted → shell burning → expansion."""
        log.info(f"[{self.star_type}] Stage: Red Giant / Supergiant")
        self.stage = "Red Giant" if self.mass_solar < 8 else "Red Supergiant"
        self.age_yr    += self.lifetime_yr * 0.1
        self.radius_solar *= 100
        self.temp_K    = 3500
        self.luminosity *= 500
        self._record({"note": "H shell burning, envelope expansion"})

    def death(self):
        """Stellar death — depends on ZAMS mass."""
        if self.mass_solar < 0.5:
            self._white_dwarf(direct=True)
        elif self.mass_solar < 8.0:
            self._planetary_nebula_white_dwarf()
        elif self.mass_solar < 20.0:
            self._supernova_neutron_star()
        else:
            self._supernova_black_hole()

    def _planetary_nebula_white_dwarf(self):
        log.info(f"[{self.star_type}] → Planetary Nebula + White Dwarf")
        self.stage = "Planetary Nebula"
        self._record({"note": "Outer envelope ejected → PN"})
        self.stage    = "White Dwarf"
        self.temp_K   = 100_000
        self.radius_solar = 0.01
        self.luminosity   = 0.01
        self._record({"note": "Degenerate C/O core — White Dwarf"})

    def _white_dwarf(self, direct=False):
        self.stage = "White Dwarf"
        self.temp_K   = 50_000 if direct else 100_000
        self.radius_solar = 0.01
        self.luminosity   = 0.001
        self._record({"note": "Direct WD (low-mass star)"})

    def _supernova_neutron_star(self):
        log.info(f"[{self.star_type}] → Core Collapse Supernova → Neutron Star")
        self.stage = "Supernova"
        self.luminosity = 1e9   # peak supernova luminosity
        self._record({"note": "Core collapse — Type II Supernova"})
        self.stage = "Neutron Star"
        self.temp_K   = 1e6
        self.radius_solar = 1.4e4 / 6.957e8   # 14 km
        self.luminosity   = 0.001
        self._record({"note": "Neutron star — pulsing remnant"})

    def _supernova_black_hole(self):
        log.info(f"[{self.star_type}] → Hypernova → Black Hole")
        self.stage = "Hypernova"
        self.luminosity = 1e10
        self._record({"note": "Hypernova / GRB — massive star death"})
        self.stage = "Black Hole"
        self.temp_K   = 0
        self.radius_solar = 0
        self.luminosity   = 0
        self._record({"note": f"Schwarzschild radius = {2*G*self.mass_kg/(9e16):.0f} m"})

    def run_full_lifecycle(self):
        """Run the complete lifecycle and return history."""
        self.nebula_stage()
        self.protostar_stage()
        self.pre_main_sequence()
        self.main_sequence()
        self.red_giant()
        self.death()
        log.info(f"Lifecycle complete — {len(self.history)} snapshots recorded.")
        return self.history
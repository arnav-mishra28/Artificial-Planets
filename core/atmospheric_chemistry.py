"""
Atmospheric chemistry and chemical evolution model.
Tracks concentrations of key molecules over time:
N2, O2, CO2, CH4, H2O, O3, H2, NH3
Uses simplified photochemical and biological reaction networks.
"""
import numpy as np
from utils.logger import get_logger

log = get_logger("AtmChem")


# Molecule molecular weights (g/mol)
MOL_WEIGHT = {
    "N2": 28.0, "O2": 32.0, "CO2": 44.0, "CH4": 16.0,
    "H2O": 18.0, "O3": 48.0, "H2": 2.0, "NH3": 17.0, "Ar": 40.0,
}


class AtmosphereChemistry:
    """
    Time-evolving atmospheric chemistry model.
    Tracks fractional abundances of molecules.
    """

    def __init__(self, initial_composition: dict, planet: dict, star: dict):
        """
        initial_composition: dict of molecule -> mole fraction
        planet: dict with mass_earth, radius_earth, eq_temp_K, water_fraction
        star:   dict with luminosity_solar, surface_temp_K, age_gyr
        """
        self.comp   = initial_composition.copy()
        self.planet = planet
        self.star   = star
        self.time_yr = 0.0
        self.history = [{"time_yr": 0.0, **self.comp.copy()}]
        self._normalize()

    def _normalize(self):
        """Ensure fractions sum to 1."""
        total = sum(self.comp.values())
        if total > 0:
            self.comp = {k: v / total for k, v in self.comp.items()}

    def _uv_flux(self):
        from core.radiation import uv_flux
        return uv_flux(
            self.star.get("luminosity_solar", 1.0),
            self.planet.get("orbit_AU", 1.0),
            self.star.get("surface_temp_K", 5778),
        )

    def photolysis_step(self, dt_yr: float):
        """
        UV photolysis reactions:
        H2O  + hv -> H2 + 0.5 O2
        CO2  + hv -> CO + 0.5 O2
        CH4  + hv -> C  + 2 H2  (simplified)
        O2   + hv -> 2O  -> O3  (at high altitude)
        """
        uv = self._uv_flux()
        uv_factor = np.log1p(uv / 100) * 1e-10 * dt_yr

        # H2O photolysis
        dh2o = min(self.comp.get("H2O", 0) * uv_factor, self.comp.get("H2O", 0))
        self.comp["H2O"]  = max(0, self.comp.get("H2O", 0) - dh2o)
        self.comp["H2"]   = self.comp.get("H2", 0) + dh2o
        self.comp["O2"]   = self.comp.get("O2", 0) + dh2o * 0.5

        # CO2 photolysis
        dco2 = min(self.comp.get("CO2", 0) * uv_factor * 0.5, self.comp.get("CO2", 0))
        self.comp["CO2"]  = max(0, self.comp.get("CO2", 0) - dco2)
        self.comp["O2"]   = self.comp.get("O2", 0) + dco2 * 0.5

        # O3 formation from O2
        do2 = self.comp.get("O2", 0) * uv_factor * 0.1
        self.comp["O2"]   = max(0, self.comp.get("O2", 0) - do2)
        self.comp["O3"]   = self.comp.get("O3", 0) + do2 * 0.7

        # CH4 oxidation by O2
        dch4 = min(self.comp.get("CH4", 0) * 1e-9 * dt_yr,
                   self.comp.get("CH4", 0))
        self.comp["CH4"]  = max(0, self.comp.get("CH4", 0) - dch4)
        self.comp["CO2"]  = self.comp.get("CO2", 0) + dch4
        self.comp["H2O"]  = self.comp.get("H2O", 0) + dch4 * 2

    def biology_step(self, dt_yr: float):
        """
        Simplified biological oxygen production (proxy for photosynthesis).
        6 CO2 + 6 H2O -> C6H12O6 + 6 O2
        Only occurs if temp and water conditions are met.
        """
        temp  = self.planet.get("eq_temp_K", 288)
        water = self.planet.get("water_fraction", 0)

        if not (250 < temp < 360 and water > 0.1):
            return

        bio_rate = 1e-11 * dt_yr * water
        dco2 = min(self.comp.get("CO2", 0) * bio_rate, self.comp.get("CO2", 0))
        dh2o = min(self.comp.get("H2O", 0) * bio_rate, self.comp.get("H2O", 0))
        produced_o2 = (dco2 + dh2o) * 0.5

        self.comp["CO2"]  = max(0, self.comp.get("CO2", 0) - dco2)
        self.comp["H2O"]  = max(0, self.comp.get("H2O", 0) - dh2o)
        self.comp["O2"]   = self.comp.get("O2", 0) + produced_o2

    def greenhouse_step(self, dt_yr: float):
        """
        CO2 outgassing from volcanic activity (increases CO2).
        Rate depends on planet mass (bigger = more geologically active).
        """
        mass = self.planet.get("mass_earth", 1.0)
        volcano_rate = 5e-12 * dt_yr * min(mass, 5.0)
        self.comp["CO2"] = min(1.0, self.comp.get("CO2", 0) + volcano_rate)
        self.comp["H2O"] = min(1.0, self.comp.get("H2O", 0) + volcano_rate * 0.3)

    def step(self, dt_yr: float):
        """Advance atmospheric chemistry by dt_yr years."""
        self.photolysis_step(dt_yr)
        self.biology_step(dt_yr)
        self.greenhouse_step(dt_yr)
        self._normalize()
        self.time_yr += dt_yr
        self.history.append({"time_yr": self.time_yr, **self.comp.copy()})

    def evolve(self, total_years: float, n_steps: int = 200):
        """Evolve chemistry over total_years."""
        dt = total_years / n_steps
        log.info(f"Evolving atmosphere chemistry for {total_years:.2e} years "
                 f"({n_steps} steps)...")
        for _ in range(n_steps):
            self.step(dt)
        log.info(f"  Final O2={self.comp.get('O2',0)*100:.2f}% | "
                 f"CO2={self.comp.get('CO2',0)*100:.3f}% | "
                 f"CH4={self.comp.get('CH4',0)*100:.4f}%")
        return self.history


def earth_like_atmosphere() -> dict:
    """Returns Earth's atmospheric composition."""
    return {"N2": 0.7808, "O2": 0.2095, "Ar": 0.0093,
            "CO2": 0.000415, "CH4": 0.00000179,
            "H2O": 0.01, "O3": 0.000001, "H2": 0.0000005}


def early_earth_atmosphere() -> dict:
    """Returns approximate early Earth atmosphere (~4 Gyr ago)."""
    return {"N2": 0.85, "CO2": 0.10, "CH4": 0.02,
            "H2O": 0.025, "H2": 0.005, "NH3": 0.0001,
            "O2": 0.0, "O3": 0.0, "Ar": 0.001}


def plot_chemistry_evolution(history: list, planet_name: str = "Planet",
                              save_path: str = None):
    """Plot atmospheric composition evolution over time."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    molecules = ["N2", "O2", "CO2", "CH4", "H2O", "O3"]
    colors    = ["#87ceeb", "#00ff88", "#ff6347", "#ffd700", "#1e90ff", "#da70d6"]
    times     = [h["time_yr"] / 1e9 for h in history]

    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=[f"{m} fraction" for m in molecules])

    for i, (mol, col) in enumerate(zip(molecules, colors)):
        row = i // 3 + 1
        c   = i % 3 + 1
        vals = [h.get(mol, 0) * 100 for h in history]
        fig.add_trace(go.Scatter(
            x=times, y=vals, mode="lines",
            line=dict(color=col, width=2),
            fill="tozeroy",
            fillcolor=col.replace("#", "rgba(").replace(
                "rgba(", "rgba(") + ",0.1)" if False else "rgba(0,0,0,0)",
            name=mol,
        ), row=row, col=c)

    fig.update_layout(
        title=f"Atmospheric Chemistry Evolution - {planet_name}",
        paper_bgcolor="#0a0a1a", plot_bgcolor="#0d0d2b",
        font=dict(color="white"), height=600, showlegend=False,
    )
    fig.update_xaxes(title_text="Time (Gyr)", color="white")
    fig.update_yaxes(title_text="Fraction (%)", color="white")

    if save_path:
        fig.write_html(save_path)
    return fig
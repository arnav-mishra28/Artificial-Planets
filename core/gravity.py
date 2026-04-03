## 📄 `core/gravity.py`

"""
Newtonian gravity engine — N-body orbital mechanics.
"""
import numpy as np
from utils.config import G


class NBodySystem:
    """N-body gravitational simulator using Leapfrog integration."""

    def __init__(self, masses, positions, velocities):
        self.masses     = np.array(masses, dtype=np.float64)          # (N,)
        self.positions  = np.array(positions, dtype=np.float64)       # (N,3)
        self.velocities = np.array(velocities, dtype=np.float64)      # (N,3)
        self.N          = len(masses)

    def _accelerations(self):
        acc = np.zeros_like(self.positions)
        for i in range(self.N):
            for j in range(self.N):
                if i == j:
                    continue
                r_vec = self.positions[j] - self.positions[i]
                r_mag = np.linalg.norm(r_vec) + 1e-10
                acc[i] += G * self.masses[j] * r_vec / r_mag**3
        return acc

    def step(self, dt: float):
        """Leapfrog (Verlet) integration — energy-conserving."""
        acc = self._accelerations()
        self.velocities += 0.5 * acc * dt
        self.positions  += self.velocities * dt
        acc2 = self._accelerations()
        self.velocities += 0.5 * acc2 * dt

    def simulate(self, dt: float, steps: int):
        """Return trajectory array of shape (steps, N, 3)."""
        traj = np.zeros((steps, self.N, 3))
        for t in range(steps):
            self.step(dt)
            traj[t] = self.positions.copy()
        return traj


def orbital_velocity(star_mass_kg: float, orbit_m: float) -> float:
    """Circular orbital velocity v = sqrt(GM/r)."""
    return np.sqrt(G * star_mass_kg / orbit_m)


def roche_limit(star_radius_m: float, star_density: float, moon_density: float) -> float:
    """Roche limit — tidal disruption boundary."""
    return star_radius_m * 2.44 * (star_density / moon_density) ** (1/3)


def hill_sphere(a_AU: float, m_planet_kg: float, m_star_kg: float) -> float:
    """Hill sphere radius — gravitational dominance."""
    from utils.config import AU
    return a_AU * AU * (m_planet_kg / (3 * m_star_kg)) ** (1/3)


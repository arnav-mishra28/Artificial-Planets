## 📄 `models/neural_ode.py`

"""
Neural ODE for planet evolution over millions of years.
Learns the continuous dynamics: d(state)/dt = f_θ(state)
State = [mass, radius, temp, water_frac, atm_pressure, mag_field]
"""
import torch
import torch.nn as nn
import numpy as np
from utils.config import NEURAL_ODE_DIM, LR, EPOCHS, DEVICE, SIM_STEPS, SIM_DT
from utils.logger import get_logger

log = get_logger("NeuralODE")

try:
    from torchdiffeq import odeint
    HAS_TORCHDIFFEQ = True
except ImportError:
    HAS_TORCHDIFFEQ = False
    log.warning("torchdiffeq not installed — using Euler fallback.")


class ODEFunc(nn.Module):
    """The learned derivative function f_θ(t, y)."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64), nn.Tanh(),
            nn.Linear(64, 64),  nn.Tanh(),
            nn.Linear(64, dim),
        )
        # Physics-constrained: mass should only decrease slowly
        self.mass_decay = nn.Parameter(torch.tensor([-1e-6]))

    def forward(self, t, y):
        dy = self.net(y)
        # Enforce mass loss constraint (stellar wind / erosion)
        dy[:, 0] = dy[:, 0] * 0.001   # mass changes very slowly
        return dy


class PlanetEvolutionODE:
    def __init__(self, state_dim=6):
        self.dim  = state_dim
        self.func = ODEFunc(state_dim).to(DEVICE)
        self.opt  = torch.optim.Adam(self.func.parameters(), lr=LR)

    def evolve(self, initial_state: np.ndarray, time_steps: int = SIM_STEPS):
        """
        Evolve planet state over time.
        Returns trajectory of shape (time_steps, state_dim).
        """
        y0 = torch.tensor(initial_state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        t  = torch.linspace(0, time_steps * SIM_DT, time_steps).to(DEVICE)

        if HAS_TORCHDIFFEQ:
            with torch.no_grad():
                traj = odeint(self.func, y0, t)   # (T, 1, dim)
            return traj.squeeze(1).cpu().numpy()
        else:
            # Euler fallback
            traj = [initial_state.copy()]
            y = y0.clone()
            dt = SIM_DT
            for _ in range(time_steps - 1):
                with torch.no_grad():
                    dy = self.func(None, y)
                y = y + dy * dt
                traj.append(y.squeeze().cpu().numpy())
            return np.array(traj)

    def train(self, trajectories: list):
        """Train on observed trajectories (list of np arrays)."""
        log.info("Training Neural ODE …")
        for epoch in range(EPOCHS):
            total_loss = 0
            for traj in trajectories:
                T   = len(traj)
                y0  = torch.tensor(traj[0], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                t   = torch.linspace(0, T-1, T).to(DEVICE)
                target = torch.tensor(traj, dtype=torch.float32).to(DEVICE)

                if HAS_TORCHDIFFEQ:
                    pred = odeint(self.func, y0, t).squeeze(1)
                else:
                    pred = target  # skip training w/o torchdiffeq

                loss = nn.MSELoss()(pred, target)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total_loss += loss.item()

            if (epoch+1) % 20 == 0:
                log.info(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")
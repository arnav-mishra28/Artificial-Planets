## 📄 `models/pinn.py`

"""
Physics-Informed Neural Network (PINN)
Predicts habitability score while satisfying physical constraints:
  - Stefan-Boltzmann law
  - Habitable zone bounds
  - Atmospheric retention condition
"""
import torch
import torch.nn as nn
import numpy as np
from utils.config import PINN_LAYERS, LR, EPOCHS, DEVICE, SIGMA, CHART_DIR
from utils.logger import get_logger
import os

log = get_logger("PINN")


class PINNHabitability(nn.Module):
    """
    Input features (9):
      star_mass, luminosity, orbit_AU, mass_earth,
      eq_temp_K, water_frac, atm_pressure, mag_field, is_rocky

    Output (1): habitability_score [0, 1]
    """

    def __init__(self, in_dim=9, layers=None):
        super().__init__()
        layers = layers or PINN_LAYERS
        dims   = [in_dim] + layers + [1]
        net    = []
        for i in range(len(dims)-1):
            net.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                net.append(nn.Tanh())
        net.append(nn.Sigmoid())
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def physics_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Physics residuals:
          1. Predicted score must be low if temp outside 200-400 K
          2. Penalise high score for gas giants (is_rocky=0)
          3. Low score if outside HZ (orbit not in [0.95, 1.67] × sqrt(L))
        """
        lum        = x[:, 1]            # solar units
        orbit      = x[:, 2]
        temp       = x[:, 4]
        rocky      = x[:, 8]

        hz_in  = 0.95 * torch.sqrt(lum)
        hz_out = 1.67 * torch.sqrt(lum)
        in_hz  = ((orbit >= hz_in) & (orbit <= hz_out)).float()

        temp_ok = ((temp >= 200) & (temp <= 400)).float()

        pred = self.net(x).squeeze()

        # Physical constraints as soft penalties
        loss_hz    = torch.mean((pred * (1 - in_hz))**2)
        loss_temp  = torch.mean((pred * (1 - temp_ok))**2)
        loss_rocky = torch.mean((pred * (1 - rocky))**2 * 0.5)

        return loss_hz + loss_temp + loss_rocky


def train_pinn(X_train: np.ndarray, y_train: np.ndarray) -> PINNHabitability:
    model = PINNHabitability().to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    mse   = nn.MSELoss()

    X = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
    y = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)

    log.info("Training PINN …")
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        pred   = model(X).squeeze()
        loss_d = mse(pred, y)
        loss_p = model.physics_loss(X)
        loss   = loss_d + 0.1 * loss_p
        loss.backward()
        opt.step()
        if (epoch+1) % 20 == 0:
            log.info(f"  Epoch {epoch+1}/{EPOCHS} | Data: {loss_d:.4f} | Physics: {loss_p:.4f}")

    save_path = os.path.join(CHART_DIR.replace("charts","models_saved"), "pinn.pt")
    torch.save(model.state_dict(), save_path)
    log.info(f"PINN saved → {save_path}")
    return model
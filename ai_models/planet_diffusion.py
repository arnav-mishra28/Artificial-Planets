import torch
import torch.nn as nn

class PlanetDiffusion(nn.Module):
    """
    Diffusion Model to generate structured planetary features from noise.
    Recursive learning: The model is retrained on 'habitable' planets found in simulation.
    """
    def __init__(self, feature_dim=12):
        super(PlanetDiffusion, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + 1, 128), nn.ReLU(), # +1 for time step
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, feature_dim)
        )

    def forward(self, x, t):
        # x: noisy planetary features, t: diffusion step
        t_emb = torch.full((x.shape[0], 1), t)
        return self.net(torch.cat([x, t_emb], dim=1))

    def sample(self, steps=100):
        """Denoising process to generate a new, realistic planet."""
        x = torch.randn(1, 12) # Start with pure noise
        for t in reversed(range(steps)):
            with torch.no_grad():
                noise_pred = self.forward(x, t)
                x = x - (1/steps) * noise_pred # Simplified Langevin dynamics
        return x
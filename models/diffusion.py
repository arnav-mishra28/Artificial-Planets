"""
Diffusion Model for planet structure generation.
Denoising Diffusion Probabilistic Model (DDPM).
Forward: x₀ → xₜ (add noise over T steps)
Reverse: xₜ → x₀ (learned denoising)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.config import DIFFUSION_STEPS, LR, EPOCHS, BATCH_SIZE, DEVICE
from utils.logger import get_logger

log = get_logger("Diffusion")


def cosine_beta_schedule(T=DIFFUSION_STEPS):
    """Cosine noise schedule (Nichol & Dhariwal 2021)."""
    t = torch.linspace(0, T, T+1)
    f = torch.cos(((t / T) + 0.008) / 1.008 * np.pi / 2) ** 2
    alphas_bar = f / f[0]
    betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


class DenoiseMLP(nn.Module):
    """Simple MLP denoiser — ε_θ(xₜ, t)."""
    def __init__(self, dim):
        super().__init__()
        self.time_emb = nn.Embedding(DIFFUSION_STEPS, 64)
        self.net = nn.Sequential(
            nn.Linear(dim + 64, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, dim),
        )

    def forward(self, x, t):
        t_emb = self.time_emb(t)
        h     = torch.cat([x, t_emb], dim=-1)
        return self.net(h)


class PlanetDiffusion:
    def __init__(self, feature_dim: int):
        self.T    = DIFFUSION_STEPS
        self.dim  = feature_dim
        self.betas = cosine_beta_schedule(self.T).to(DEVICE)
        self.alphas     = 1.0 - self.betas
        self.alpha_bar  = torch.cumprod(self.alphas, dim=0)
        self.model = DenoiseMLP(feature_dim).to(DEVICE)

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion q(xₜ|x₀)."""
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].unsqueeze(-1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise

    @torch.no_grad()
    def p_sample(self, x, t_idx):
        """Single reverse-diffusion step."""
        t_tensor = torch.full((x.shape[0],), t_idx,
                               dtype=torch.long, device=DEVICE)
        pred_noise = self.model(x, t_tensor)
        beta  = self.betas[t_idx]
        alpha = self.alphas[t_idx]
        ab    = self.alpha_bar[t_idx]
        coef  = beta / (1 - ab).sqrt()
        mean  = (1 / alpha.sqrt()) * (x - coef * pred_noise)
        if t_idx > 0:
            noise = torch.randn_like(x)
            return mean + beta.sqrt() * noise
        return mean

    @torch.no_grad()
    def generate(self, n=5):
        """Generate n new planet feature vectors."""
        x = torch.randn(n, self.dim, device=DEVICE)
        for t in reversed(range(self.T)):
            x = self.p_sample(x, t)
        return x.cpu().numpy()

    def train(self, X: np.ndarray):
        opt = torch.optim.Adam(self.model.parameters(), lr=LR)
        ds  = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        log.info("Training Diffusion Model …")
        for epoch in range(EPOCHS):
            idx     = torch.randperm(len(ds))[:BATCH_SIZE]
            x0      = ds[idx]
            t       = torch.randint(0, self.T, (BATCH_SIZE,), device=DEVICE)
            xt, eps = self.q_sample(x0, t)
            pred    = self.model(xt, t)
            loss    = F.mse_loss(pred, eps)
            opt.zero_grad(); loss.backward(); opt.step()
            if (epoch+1) % 20 == 0:
                log.info(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {loss:.4f}")
        log.info("Diffusion model trained.")



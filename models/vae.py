"""
Variational Autoencoder (VAE)
Generates new planet configurations in latent space.
Encoder → μ, logσ² → reparametrize → Decoder → planet features
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.config import VAE_LATENT_DIM, LR, EPOCHS, BATCH_SIZE, DEVICE
from utils.logger import get_logger
import os

log = get_logger("VAE")


class Encoder(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.mu  = nn.Linear(64, latent_dim)
        self.lv  = nn.Linear(64, latent_dim)   # log-variance

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.mu(h), self.lv(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 64)
        self.fc2 = nn.Linear(64, 128)
        self.out = nn.Linear(128, out_dim)

    def forward(self, z):
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        return self.out(h)


class PlanetVAE(nn.Module):
    def __init__(self, feature_dim, latent_dim=VAE_LATENT_DIM):
        super().__init__()
        self.encoder = Encoder(feature_dim, latent_dim)
        self.decoder = Decoder(latent_dim, feature_dim)
        self.latent_dim = latent_dim

    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, lv = self.encoder(x)
        z = self.reparametrize(mu, lv)
        return self.decoder(z), mu, lv

    def generate(self, n=5):
        """Sample n new planets from prior N(0,I)."""
        self.eval()
        with torch.no_grad():
            z = torch.randn(n, self.latent_dim).to(DEVICE)
            return self.decoder(z).cpu().numpy()


def vae_loss(recon, x, mu, logvar):
    recon_loss = F.mse_loss(recon, x, reduction='sum')
    kl_loss    = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())
    return recon_loss + kl_loss


def train_vae(X: np.ndarray) -> PlanetVAE:
    feat_dim = X.shape[1]
    model    = PlanetVAE(feat_dim).to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=LR)

    dataset  = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    loader   = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(dataset),
        batch_size=BATCH_SIZE, shuffle=True
    )

    log.info("Training VAE …")
    for epoch in range(EPOCHS):
        total_loss = 0
        for (batch,) in loader:
            opt.zero_grad()
            recon, mu, lv = model(batch)
            loss = vae_loss(recon, batch, mu, lv)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (epoch+1) % 20 == 0:
            log.info(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.2f}")

    log.info("VAE trained.")
    return model
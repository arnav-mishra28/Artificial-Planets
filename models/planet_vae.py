import torch
import torch.nn as nn
import torch.nn.functional as F

class PlanetVAE(nn.Module):
    """Generates planetary parameters based on learned habitability patterns."""
    def __init__(self, input_dim=6, latent_dim=3):
        super(PlanetVAE, self).__init__()
        # Encoder: Parameters -> Latent Space
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(),
            nn.Linear(16, latent_dim * 2) # mu and logvar
        )
        # Decoder: Latent Space -> Parameters
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16), nn.ReLU(),
            nn.Linear(16, input_dim), nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=-1)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def generate_planet(self):
        """Samples from latent space to create a new planet."""
        z = torch.randn(1, 3)
        return self.decoder(z).detach().numpy()[0]
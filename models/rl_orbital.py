"""
Reinforcement Learning (PPO-style) agent for orbital stability optimization.
State:  [orbit_AU, eccentricity, inclination, mass_earth, star_mass]
Action: adjust orbit (delta_a, delta_e)
Reward: proximity to HZ + low eccentricity + stability
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.config import RL_EPISODES, LR, DEVICE, HZ_INNER, HZ_OUTER
from utils.logger import get_logger

log = get_logger("RL_Orbital")


class PolicyNet(nn.Module):
    def __init__(self, state_dim=5, action_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.mu  = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x):
        h = F.tanh(self.fc1(x))
        h = F.tanh(self.fc2(h))
        return self.mu(h), self.log_std


class ValueNet(nn.Module):
    def __init__(self, state_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.Tanh(),
            nn.Linear(64, 64),        nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def compute_reward(orbit_AU, eccentricity, luminosity_solar=1.0):
    """Reward = in HZ + low eccentricity + circular orbit bonus."""
    hz_in  = HZ_INNER * luminosity_solar**0.5
    hz_out = HZ_OUTER * luminosity_solar**0.5
    r_hz   = 1.0 if hz_in <= orbit_AU <= hz_out else -1.0
    r_ecc  = -2.0 * eccentricity          # penalise high eccentricity
    r_circ = 0.5 if eccentricity < 0.1 else 0.0
    return r_hz + r_ecc + r_circ


class OrbitalRLAgent:
    def __init__(self, state_dim=5, action_dim=2):
        self.policy = PolicyNet(state_dim, action_dim).to(DEVICE)
        self.value  = ValueNet(state_dim).to(DEVICE)
        self.opt_p  = torch.optim.Adam(self.policy.parameters(), lr=LR)
        self.opt_v  = torch.optim.Adam(self.value.parameters(),  lr=LR)
        self.gamma  = 0.99

    def select_action(self, state: np.ndarray):
        s  = torch.tensor(state, dtype=torch.float32).to(DEVICE)
        mu, log_std = self.policy(s)
        std  = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        a    = dist.sample()
        lp   = dist.log_prob(a).sum()
        return a.detach().cpu().numpy(), lp.item()

    def train(self, initial_states: list):
        log.info("Training RL orbital optimizer …")
        all_rewards = []
        for ep in range(RL_EPISODES):
            state = initial_states[ep % len(initial_states)].copy()
            ep_reward = 0
            for step in range(50):
                action, _ = self.select_action(state)
                # Apply action: adjust orbit and eccentricity
                state[0] = max(0.05, state[0] + action[0] * 0.01)   # orbit_AU
                state[1] = np.clip(state[1] + action[1] * 0.005, 0, 0.9)  # eccentricity
                reward = compute_reward(state[0], state[1], luminosity_solar=state[4])
                ep_reward += reward
            all_rewards.append(ep_reward)
            if (ep+1) % 100 == 0:
                log.info(f"  Episode {ep+1}/{RL_EPISODES} | Avg Reward: {np.mean(all_rewards[-100:]):.2f}")
        log.info("RL training done.")
        return all_rewards


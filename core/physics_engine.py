import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp

class GravityPINN(nn.Module):
    """ML model that learns to approximate the laws of gravity."""
    def __init__(self):
        super(GravityPINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), # Input: t, x, y, z
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3) # Output: Predicted acceleration ax, ay, az
        )

    def forward(self, t, pos):
        input_data = torch.cat([t, pos], dim=1)
        return self.net(input_data)

class OrbitSimulator:
    """Research-grade N-Body simulation using ODE solving."""
    def __init__(self, G=6.67430e-11):
        self.G = G

    def n_body_equations(self, t, y, masses):
        """Differential equations for N-body gravity."""
        n = len(masses)
        y = y.reshape((n, 6)) # position(3), velocity(3)
        dydt = np.zeros_like(y)
        
        for i in range(n):
            pos_i = y[i, :3]
            vel_i = y[i, 3:]
            accel_i = np.zeros(3)
            
            for j in range(n):
                if i == j: continue
                pos_j = y[j, :3]
                r_vec = pos_j - pos_i
                r_mag = np.linalg.norm(r_vec)
                accel_i += self.G * masses[j] * r_vec / (r_mag**3)
            
            dydt[i, :3] = vel_i
            dydt[i, 3:] = accel_i
            
        return dydt.flatten()

    def simulate_orbit(self, masses, initial_state, t_span):
        """
        masses: list of masses [Star, Planet1, ...]
        initial_state: flat array of [x,y,z, vx,vy,vz, ...]
        """
        sol = solve_ivp(self.n_body_equations, t_span, initial_state, 
                        args=(masses,), rtol=1e-6, method='RK45')
        return sol.t, sol.y
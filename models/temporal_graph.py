"""
Temporal Graph Network (TGN) for multi-planet system dynamics.
Nodes = planets, Edges = gravitational interactions.
Learns how planet properties evolve together over time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
import numpy as np
from utils.config import TGN_HIDDEN, LR, EPOCHS, DEVICE
from utils.logger import get_logger

log = get_logger("TGN")


class GraphConvLayer(nn.Module):
    """Simple graph convolution: h_i = W(x_i + sum_j x_j / degree)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        agg    = adj @ x / degree
        return F_torch.relu(self.W(x + agg))


class TemporalGraphNetwork(nn.Module):
    """
    TGN processes a sequence of planetary system snapshots.
    Input:  (T, N, F)  -- T time-steps, N planets, F features
    Output: (T, N, 1)  -- habitability score per planet per time
    """
    def __init__(self, feat_dim, hidden=TGN_HIDDEN):
        super().__init__()
        self.gcn1 = GraphConvLayer(feat_dim, hidden)
        self.gcn2 = GraphConvLayer(hidden, hidden)
        self.gru  = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x_seq, adj):
        """
        x_seq: (T, N, F)
        adj:   (N, N)
        """
        T, N, F = x_seq.shape
        h_seq = []
        for t in range(T):
            h = self.gcn1(x_seq[t], adj)   # (N, hidden)
            h = self.gcn2(h, adj)
            h_seq.append(h.unsqueeze(0))

        h_seq = torch.cat(h_seq, dim=0)    # (T, N, hidden)

        # GRU per planet across time
        h_flat = h_seq.permute(1, 0, 2)   # (N, T, hidden)
        out, _ = self.gru(h_flat)          # (N, T, hidden)
        out    = out.permute(1, 0, 2)      # (T, N, hidden)

        scores = self.head(out)            # (T, N, 1)
        return scores


def build_gravity_adjacency(orbits_AU: np.ndarray) -> np.ndarray:
    """
    Build adjacency matrix weighted by inverse squared distance.
    A_ij = 1 / |r_i - r_j|^2  (normalized)
    """
    N   = len(orbits_AU)
    adj = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                d = abs(orbits_AU[i] - orbits_AU[j])
                adj[i, j] = 1.0 / (d ** 2 + 1e-6)
    # Normalize rows
    row_max = adj.max()
    if row_max > 0:
        adj /= row_max
    return adj


def train_tgn(X_seq: np.ndarray, adj: np.ndarray) -> TemporalGraphNetwork:
    """
    X_seq: (T, N, F) numpy array
    adj:   (N, N)   gravity adjacency
    """
    T, N, F = X_seq.shape
    model   = TemporalGraphNetwork(F).to(DEVICE)
    opt     = torch.optim.Adam(model.parameters(), lr=LR)

    # Use nn.MSELoss — avoids the F name collision entirely
    criterion = nn.MSELoss()

    x_t = torch.tensor(X_seq, dtype=torch.float32).to(DEVICE)
    a_t = torch.tensor(adj,   dtype=torch.float32).to(DEVICE)

    log.info("Training TGN ...")
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        scores = model(x_t, a_t)           # (T, N, 1)
        target = x_t[:, :, -1:]            # last feature as proxy label
        loss   = criterion(scores, target.clamp(0, 1))
        loss.backward()
        opt.step()
        if (epoch + 1) % 20 == 0:
            log.info(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.4f}")

    log.info("TGN training complete.")
    return model
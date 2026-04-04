import torch
import torch.nn as nn
import torch.nn.functional as F

class HabitabilityNet(nn.Module):
    """
    Research-Grade Multi-Output Neural Network.
    Predicts multiple habitability markers based on planetary physics.
    """
    def __init__(self, input_dim=12):
        super(HabitabilityNet, self).__init__()
        
        # Shared Feature Extractor (The "Understanding" layer)
        self.shared_layer = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Output Head 1: Water Probability (Liquid water presence)
        self.water_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Output Head 2: Oxygen/Atmosphere Presence
        self.oxygen_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Output Head 3: Orbital/Tectonic Stability Index
        self.stability_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Output Head 4: Final Habitability Score (The aggregate)
        self.final_score_head = nn.Sequential(
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # If input is a numpy array, convert to torch tensor
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        
        # Ensure input has batch dimension
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # Pass through shared layers
        features = self.shared_layer(x)
        
        # Split into multi-output predictions
        water = self.water_head(features)
        oxygen = self.oxygen_head(features)
        stability = self.stability_head(features)
        score = self.final_score_head(features)
        
        # Return as a dictionary for easy access in main.py
        return {
            'water_prob': water.item(),
            'oxygen_prob': oxygen.item(),
            'stability_index': stability.item(),
            'habitability_index': score.item()
        }

# --- Quick Test to ensure it works ---
if __name__ == "__main__":
    # Test with a random planet feature vector (12 dimensions)
    model = HabitabilityNet(input_dim=12)
    test_planet = torch.randn(1, 12)
    results = model(test_planet)
    print("✅ HabitabilityNet functioning correctly!")
    print(f"Results: {results}")
import torch
import torch.nn as nn

class SystemTransformer(nn.Module):
    """
    Transformer that learns the temporal evolution of a star system.
    Input: [Star_Mass, Planet_Dist, Gas_Comp, Time_Step]
    Output: [Future_State, Habitability_Shift]
    """
    def __init__(self):
        super(SystemTransformer, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=16, nhead=4)
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=6)
        self.predictor = nn.Linear(16, 2) # [Future_State, Habitability_Change]

    def forward(self, src):
        # src shape: (sequence_length, batch, feature_dim)
        out = self.transformer(src)
        return self.predictor(out[-1]) # Predict based on last state
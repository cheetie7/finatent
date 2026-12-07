"""Small encoders shared by stock-ranking model components."""
from torch import nn


class FactorEncoder(nn.Sequential):
    def __init__(self, input_dim=20, hidden_dims=(64, 32), dropout=0.2):
        first, second = hidden_dims
        super().__init__(
            nn.Linear(input_dim, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(),
        )


class MarketEncoder(nn.Sequential):
    def __init__(self, input_dim=3, hidden_dim=8):
        super().__init__(nn.Linear(input_dim, hidden_dim), nn.ReLU())

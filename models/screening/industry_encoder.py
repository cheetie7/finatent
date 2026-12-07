"""Encode the eight numeric industry features without changing their definitions."""
from torch import nn


class IndustryEncoder(nn.Sequential):
    def __init__(self, input_dim=8, hidden_dims=(64, 16), dropout=0.2):
        first, second = hidden_dims
        super().__init__(
            nn.Linear(input_dim, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(),
        )

"""Factor and market encoders followed by raw excess-return regression."""
import torch
from torch import nn

from models.screening.encoders import FactorEncoder, MarketEncoder


class FactorMLP(nn.Module):
    def __init__(self, factor_dim=20, market_dim=3, factor_hidden_dims=(64, 32),
                 market_hidden_dim=8, head_hidden_dim=32, dropout=0.2):
        super().__init__()
        self.factor_dim = factor_dim
        self.market_dim = market_dim
        self.factor_encoder = FactorEncoder(factor_dim, factor_hidden_dims, dropout)
        self.market_encoder = MarketEncoder(market_dim, market_hidden_dim)
        self.regression_head = nn.Sequential(
            nn.Linear(factor_hidden_dims[-1] + market_hidden_dim, head_hidden_dim),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, quant_factors, market_features):
        if (quant_factors.ndim != 2 or market_features.ndim != 2
                or quant_factors.shape[1] != self.factor_dim
                or market_features.shape[1] != self.market_dim
                or quant_factors.shape[0] != market_features.shape[0]):
            raise ValueError("Expected matching batches of [B,factor_dim] and [B,market_dim]")
        if not (torch.isfinite(quant_factors).all() and torch.isfinite(market_features).all()):
            raise ValueError("FactorMLP requires finite inputs from the Dataset")
        factors = self.factor_encoder(quant_factors)
        market = self.market_encoder(market_features)
        return self.regression_head(torch.cat((factors, market), dim=-1))

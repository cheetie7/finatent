"""Fuse stock history, factors, industry features and market context."""
import torch
from torch import nn

from models.screening.encoders import FactorEncoder, MarketEncoder
from models.screening.time_series_encoder import TimeSeriesEncoder
from models.screening.industry_encoder import IndustryEncoder


class IndustryAwareLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, window_length=60,
                 factor_dim=20, factor_hidden_dims=(64, 32),
                 industry_dim=8, industry_hidden_dims=(64, 16),
                 market_dim=3, market_hidden_dim=8, head_hidden_dims=(64, 32),
                 dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.window_length = window_length
        self.factor_dim = factor_dim
        self.market_dim = market_dim
        self.industry_dim = industry_dim
        self.time_series_encoder = TimeSeriesEncoder(input_size, hidden_size)
        self.factor_encoder = FactorEncoder(factor_dim, factor_hidden_dims, dropout)
        self.industry_encoder = IndustryEncoder(industry_dim, industry_hidden_dims, dropout)
        self.market_encoder = MarketEncoder(market_dim, market_hidden_dim)
        first, second = head_hidden_dims
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size + factor_hidden_dims[-1] + industry_hidden_dims[-1] + market_hidden_dim, first),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(second, 1),
        )

    def forward(self, stock_sequence, quant_factors, industry_features, market_features):
        if (stock_sequence.ndim != 3
                or stock_sequence.shape[1:] != (self.window_length, self.input_size)
                or quant_factors.ndim != 2 or quant_factors.shape[1] != self.factor_dim
                or industry_features.ndim != 2 or industry_features.shape[1] != self.industry_dim
                or market_features.ndim != 2 or market_features.shape[1] != self.market_dim
                or not stock_sequence.shape[0] == quant_factors.shape[0] == industry_features.shape[0] == market_features.shape[0]):
            raise ValueError("Expected matching [B,window_length,input_size], [B,factor_dim], [B,industry_dim], [B,market_dim]")
        if not all(torch.isfinite(value).all()
                   for value in (stock_sequence, quant_factors, industry_features, market_features)):
            raise ValueError("IndustryAwareLSTM requires finite inputs from the Dataset")
        history = self.time_series_encoder(stock_sequence)
        factors = self.factor_encoder(quant_factors)
        industry = self.industry_encoder(industry_features)
        market = self.market_encoder(market_features)
        return self.regression_head(torch.cat((history, factors, industry, market), dim=-1))

"""Stock history and market context regression baseline."""
import torch
from torch import nn

from models.screening.encoders import MarketEncoder
from models.screening.time_series_encoder import TimeSeriesEncoder


class StockLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, window_length=60,
                 market_dim=3, market_hidden_dim=8, head_hidden_dim=32, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.window_length = window_length
        self.market_dim = market_dim
        self.time_series_encoder = TimeSeriesEncoder(input_size, hidden_size)
        self.market_encoder = MarketEncoder(market_dim, market_hidden_dim)
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size + market_hidden_dim, head_hidden_dim),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, stock_sequence, market_features):
        if (stock_sequence.ndim != 3
                or stock_sequence.shape[1:] != (self.window_length, self.input_size)
                or market_features.ndim != 2 or market_features.shape[1] != self.market_dim
                or stock_sequence.shape[0] != market_features.shape[0]):
            raise ValueError("Expected complete [B,window_length,input_size] and matching [B,market_dim]")
        if not (torch.isfinite(stock_sequence).all() and torch.isfinite(market_features).all()):
            raise ValueError("StockLSTM requires finite inputs from the Dataset")
        history = self.time_series_encoder(stock_sequence)
        market = self.market_encoder(market_features)
        return self.regression_head(torch.cat((history, market), dim=-1))

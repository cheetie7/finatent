"""Encode complete, chronologically ordered stock histories."""
from torch import nn


class TimeSeriesEncoder(nn.Module):
    def __init__(self, input_size=8, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=1, batch_first=True, bidirectional=False)

    def forward(self, stock_sequence):
        _, (hidden, _) = self.lstm(stock_sequence)
        return hidden[-1]

"""Model adapters preserve the existing forward signatures."""
from torch import nn

from models.screening.factor_mlp import FactorMLP
from models.screening.stock_lstm import StockLSTM
from models.screening.lstm_factor import LSTMFactorModel
from models.screening.industry_aware_lstm import IndustryAwareLSTM

REGISTRY = {
    "factor_mlp": (FactorMLP, ("quant_factors", "market_features")),
    "stock_lstm": (StockLSTM, ("stock_sequence", "market_features")),
    "lstm_factors": (LSTMFactorModel, ("stock_sequence", "quant_factors", "market_features")),
    "industry_aware": (IndustryAwareLSTM, ("stock_sequence", "quant_factors", "industry_features", "market_features")),
}


class ModelAdapter(nn.Module):
    def __init__(self, name, config):
        super().__init__()
        constructor, self.fields = REGISTRY[name]
        self.model = constructor(**config)

    def forward(self, batch):
        return self.model(**{name: batch[name] for name in self.fields})


def create_model(name, config):
    return ModelAdapter(name, config)

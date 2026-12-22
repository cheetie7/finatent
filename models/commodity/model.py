"""Configurable four-branch regression architecture for Fundamental V2."""
from collections import OrderedDict
from numbers import Integral
import torch
from torch import nn


def mlp(input_size, hidden_sizes, output_size, activate_output=False):
    layers = []
    previous = input_size
    for width in hidden_sizes:
        layers.extend([nn.Linear(previous, width), nn.ReLU()])
        previous = width
    layers.append(nn.Linear(previous, output_size))
    if activate_output:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def masked_input(values, mask):
    if values.shape != mask.shape:
        raise ValueError("Feature and mask shapes must match")
    mask = mask.bool()
    return torch.where(mask, values, torch.zeros_like(values)), mask.to(values.dtype)


class SequenceEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, sequence_length=60, num_layers=1):
        super().__init__()
        self.input_size = input_size
        self.sequence_length = sequence_length
        self.output_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)

    def forward(self, values, mask=None):
        if values.ndim != 3 or values.shape[1:] != (self.sequence_length, self.input_size):
            raise ValueError(f"Expected [B,{self.sequence_length},{self.input_size}]")
        if mask is not None:
            values, _ = masked_input(values, mask)
        _, (hidden, _) = self.lstm(values)
        return hidden[-1]


class CommodityEncoder(SequenceEncoder):
    def __init__(self, input_size=4, hidden_size=32, sequence_length=60, num_layers=1):
        super().__init__(input_size, hidden_size, sequence_length, num_layers)


class StockEncoder(SequenceEncoder):
    def __init__(self, input_size=6, hidden_size=64, sequence_length=60, num_layers=1):
        super().__init__(input_size, hidden_size, sequence_length, num_layers)


class FactorEncoder(nn.Module):
    def __init__(self, input_size=12, hidden_sizes=(64,), output_size=32):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.network = mlp(2 * input_size, hidden_sizes, output_size, activate_output=True)

    def forward(self, values, mask):
        if values.ndim != 2 or values.shape[1] != self.input_size:
            raise ValueError(f"Expected [B,{self.input_size}]")
        values, mask = masked_input(values, mask)
        return self.network(torch.cat((values, mask), dim=-1))


class FundamentalEncoder(nn.Module):
    def __init__(self, input_size=6, quarters=4, hidden_sizes=(64,), output_size=32):
        super().__init__()
        self.input_size = input_size
        self.quarters = quarters
        self.output_size = output_size
        self.network = mlp(2 * input_size * quarters, hidden_sizes, output_size, activate_output=True)

    def forward(self, values, mask):
        if values.ndim != 3 or values.shape[1:] != (self.quarters, self.input_size):
            raise ValueError(f"Expected [B,{self.quarters},{self.input_size}]")
        values, mask = masked_input(values, mask)
        # The Dataset supplies oldest-to-newest quarters; preserve their ordering.
        return self.network(torch.cat((values, mask), dim=-1).flatten(start_dim=1))


ENCODERS = {
    "commodity": CommodityEncoder,
    "stock": StockEncoder,
    "factor": FactorEncoder,
    "fundamental": FundamentalEncoder,
}


class CommodityReturnModel(nn.Module):
    def __init__(self, branches, encoder_config, head_hidden_sizes=(128, 64), fusion_dropout=0.0,
                 commodity_lookback=None):
        super().__init__()
        self.branches = tuple(branches)
        if not self.branches or len(set(self.branches)) != len(self.branches) or set(self.branches) - ENCODERS.keys():
            raise ValueError("Require distinct, supported model branches")
        encoder_options = {name: dict(encoder_config[name]) for name in self.branches}
        self.commodity_lookback = commodity_lookback
        if commodity_lookback is not None and "commodity" in self.branches:
            self.commodity_input_length = encoder_options["commodity"].get("sequence_length", 60)
            if (not isinstance(commodity_lookback, Integral) or isinstance(commodity_lookback, bool)
                    or not 1 <= commodity_lookback <= self.commodity_input_length):
                raise ValueError("commodity_lookback must be a positive integer within the source window")
            encoder_options["commodity"]["sequence_length"] = int(commodity_lookback)
        self.encoders = nn.ModuleDict({
            name: ENCODERS[name](**encoder_options[name]) for name in self.branches
        })
        self.embedding_size = sum(encoder.output_size for encoder in self.encoders.values())
        if not 0 <= fusion_dropout <= 1:
            raise ValueError("fusion_dropout must be between 0 and 1")
        self.head = mlp(self.embedding_size, head_hidden_sizes, 1)
        if fusion_dropout:
            # Keep the original Linear module names and weights compatible with existing checkpoints.
            layers = OrderedDict()
            for name, layer in self.head.named_children():
                layers[name] = layer
                if isinstance(layer, nn.ReLU):
                    layers[f"dropout_{name}"] = nn.Dropout(fusion_dropout)
            self.head = nn.Sequential(layers)
        self.fields = tuple(key for name in self.branches for key in (f"{name}_x", f"{name}_mask"))

    def encode(self, batch):
        embeddings = {}
        for name, encoder in self.encoders.items():
            values, mask = batch[f"{name}_x"], batch[f"{name}_mask"]
            if name == "commodity" and self.commodity_lookback is not None:
                if values.ndim != 3 or values.shape[1] != self.commodity_input_length or mask.shape != values.shape:
                    raise ValueError("Commodity values and mask must contain the original input window")
                values = values[:, -self.commodity_lookback:, :]
                mask = mask[:, -self.commodity_lookback:, :]
            embeddings[name] = encoder(values, mask)
        return embeddings

    def forward(self, batch):
        embeddings = self.encode(batch)
        return self.head(torch.cat(list(embeddings.values()), dim=-1))


def create_model(config, model_name):
    return CommodityReturnModel(config["models"][model_name], config["encoders"],
                                config["head_hidden_sizes"], config.get("fusion_dropout", 0.0),
                                config.get("commodity_lookback"))


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

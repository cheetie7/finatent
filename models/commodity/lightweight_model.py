"""Lightweight variant of the frozen multi-branch model, with quarterly GRU."""
from copy import deepcopy

from torch import nn
import torch

from models.commodity.model import create_model, masked_input
from models.commodity.fusion_dropout_experiment import AuditedTrainer
from models.commodity.trainer import make_scheduler


class FundamentalGRU(nn.Module):
    def __init__(self, input_size=6, quarters=4, hidden_size=8):
        super().__init__()
        self.input_size = input_size
        self.quarters = quarters
        self.output_size = hidden_size
        self.gru = nn.GRU(2 * input_size, hidden_size, batch_first=True)

    def forward(self, values, mask):
        if values.ndim != 3 or values.shape[1:] != (self.quarters, self.input_size):
            raise ValueError(f"Expected [B,{self.quarters},{self.input_size}]")
        values, mask = masked_input(values, mask)
        _, hidden = self.gru(torch.cat((values, mask), dim=-1))
        return hidden[-1]


def lightweight_config(original, output_dir):
    config = deepcopy(original)
    config['output_dir'] = str(output_dir)
    config['encoders']['stock']['hidden_size'] = 16
    config['encoders']['commodity']['hidden_size'] = 4
    config['encoders']['factor'].update(hidden_sizes=[8], output_size=8)
    config['encoders']['fundamental'].update(hidden_sizes=[8], output_size=8)
    config['fundamental_encoder'] = 'gru'
    config['head_hidden_sizes'] = [16]
    return config


def install_gru(model, config):
    if config['fundamental_encoder'] != 'gru' or 'fundamental' not in model.branches:
        raise ValueError('The lightweight M5/M6 models require a fundamental GRU')
    options = config['encoders']['fundamental']
    model.encoders['fundamental'] = FundamentalGRU(options['input_size'], options['quarters'], options['output_size'])
    return model


def create_lightweight_model(config, name):
    # Reuse the frozen fusion, branch ordering, lookback slicing and mask logic.
    return install_gru(create_model(config, name), config)


class LightweightTrainer(AuditedTrainer):
    def __init__(self, config, commodity, model_name, directory):
        super().__init__(config, commodity, model_name, directory)
        self.model = install_gru(self.model, config).to(self.device)
        # The GRU must be included in the optimizer; rebuild it before any updates.
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg['learning_rate'],
                                           weight_decay=self.cfg['weight_decay'])
        self.scheduler = make_scheduler(self.optimizer, self.cfg['scheduler'])

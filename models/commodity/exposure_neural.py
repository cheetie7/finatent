"""Individual-stock rank networks for M8 and M9; M4 remains external to Torch."""
import torch
from torch import nn

from data.commodity.exposure_neural_dataset import STATIC_COLUMNS, STOCK_COLUMNS, WINDOW
from models.commodity.model import SequenceEncoder, masked_input


class MaskedStockEncoder(SequenceEncoder):
    """Chronological LSTM over valid steps; padding never changes the last valid state."""
    def __init__(self):
        super().__init__(len(STOCK_COLUMNS), 32, WINDOW)

    def forward(self, values, mask):
        if values.ndim != 3 or values.shape[1:] != (self.sequence_length,self.input_size):
            raise ValueError(f'Expected [B,{self.sequence_length},{self.input_size}]')
        values, mask = masked_input(values, mask)
        valid = mask.bool().any(dim=-1)
        time = torch.arange(self.sequence_length, device=values.device).expand_as(valid)
        # Compact valid steps in their original order, moving all padding to the right.
        order = torch.where(valid, time, time+self.sequence_length).argsort(dim=1)
        compact = values.gather(1, order.unsqueeze(-1).expand_as(values))
        sequence, _ = self.lstm(compact)
        lengths = valid.sum(dim=1)
        last = sequence.gather(1, (lengths-1).clamp_min(0)[:,None,None].expand(-1,1,self.output_size)).squeeze(1)
        return torch.where(lengths[:,None]>0, last, torch.zeros_like(last))


def static_input(batch):
    x, m = masked_input(batch['static_x'], batch['static_mask'])
    if x.ndim != 2 or x.shape[-1] != len(STATIC_COLUMNS):
        raise ValueError('Expected 19 static values and masks')
    return torch.cat((x,m),dim=-1)


class HierarchicalMLP(nn.Module):
    fields = ('static_x','static_mask')

    def __init__(self, dropout=.1):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(38,64), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(64,32), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(32,1))

    def forward(self, batch):
        return self.network(static_input(batch))


class HierarchicalLSTMMLP(nn.Module):
    fields = ('static_x','static_mask','stock_x','stock_mask')

    def __init__(self, dropout=.1):
        super().__init__()
        self.stock_encoder = MaskedStockEncoder()
        self.factor_encoder = nn.Sequential(nn.Linear(38,64), nn.ReLU(), nn.Dropout(dropout),
                                            nn.Linear(64,32), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(64,32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32,1))

    def forward(self,batch):
        stock = self.stock_encoder(batch['stock_x'],batch['stock_mask'])
        factor = self.factor_encoder(static_input(batch))
        return self.fusion(torch.cat((stock,factor),dim=-1))


def create_model(name, dropout=.1):
    models = {'M8':HierarchicalMLP, 'M9':HierarchicalLSTMMLP}
    if name not in models:
        raise ValueError(f'Unknown neural model {name}')
    return models[name](dropout)

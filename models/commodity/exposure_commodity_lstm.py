"""Shared commodity-state sequence ranker and frozen secondary-key combinations."""
import torch
from torch import nn

from data.commodity.exposure_commodity_sequence import WINDOW, COLUMNS
from models.commodity.model import SequenceEncoder, masked_input


class CommodityStateEncoder(SequenceEncoder):
    def __init__(self):
        super().__init__(len(COLUMNS),16,WINDOW)

    def forward(self,values,mask):
        if values.ndim != 3 or values.shape[1:]!=(self.sequence_length,self.input_size):
            raise ValueError(f'Expected [B,{self.sequence_length},{self.input_size}]')
        values,mask=masked_input(values,mask)
        valid=mask.bool().any(dim=-1)
        time=torch.arange(self.sequence_length,device=values.device).expand_as(valid)
        # Preserve valid temporal order and remove only wholly missing market snapshots.
        order=torch.where(valid,time,time+self.sequence_length).argsort(dim=1)
        compact=values.gather(1,order.unsqueeze(-1).expand_as(values))
        sequence,_=self.lstm(compact)
        lengths=valid.sum(dim=1)
        last=sequence.gather(1,(lengths-1).clamp_min(0)[:,None,None].expand(-1,1,self.output_size)).squeeze(1)
        return torch.where(lengths[:,None]>0,last,torch.zeros_like(last))


class CommodityStateLSTM(nn.Module):
    fields=('commodity_x','commodity_mask')

    def __init__(self,dropout=.1):
        super().__init__()
        self.encoder=CommodityStateEncoder()
        self.head=nn.Sequential(nn.Linear(16,8),nn.ReLU(),nn.Dropout(dropout),nn.Linear(8,1))

    def forward(self,batch):
        return self.head(self.encoder(batch['commodity_x'],batch['commodity_mask']))


def weighted_group_mse(score,target,count,within_variance=None):
    """The expanded stock MSE equals weighted mean-label MSE plus within-group variance."""
    score,target,count=score.reshape(-1),target.reshape(-1),count.reshape(-1)
    value=(score-target).square()
    if within_variance is not None:
        value=value+within_variance.reshape(-1)
    return (count*value).sum()/count.sum()

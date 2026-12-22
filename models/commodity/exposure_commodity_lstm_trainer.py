"""Explicit fixed-epoch training interface for one commodity LSTM and three frozen combinations."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from data.commodity.exposure_commodity_sequence import SECONDARY, TARGET, hash_file
from data.commodity.exposure_hierarchical_ranking import lexicographic_rank
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from models.commodity.exposure_neural_trainer import select_device, rank_metrics
from models.commodity.exposure_commodity_lstm import CommodityStateLSTM, weighted_group_mse
from models.commodity.trainer import seed_everything

DEFAULT_CONFIG=Path('config/exposure_commodity_lstm.yaml')
PRIMARY='Commodity_score'


def make_loader(data,split,config,evaluation=False):
    return DataLoader(data.dataset(split),batch_size=config['batch_size'],shuffle=split=='train' and not evaluation,
                      num_workers=config['num_workers'],generator=torch.Generator().manual_seed(config['seed']),drop_last=False)


def hierarchical_rankings(stock, group_scores):
    """Expand one score per combination/date, then apply the unchanged lexicographic tie rule."""
    frame=stock.merge(group_scores[['sequence_index',PRIMARY]],on='sequence_index',validate='many_to_one',how='left')
    if len(frame)!=len(stock) or not np.isfinite(frame[[PRIMARY,*SECONDARY.values()]].to_numpy(float)).all():
        raise ValueError('Missing or nonfinite score')
    if not frame.groupby(['prediction_date','group'])[PRIMARY].nunique().eq(1).all():
        raise ValueError('Primary scores must be identical within each commodity combination')
    for _, indexes in frame.groupby('prediction_date',sort=True).indices.items():
        day=frame.iloc[indexes]
        primary=day[PRIMARY].to_numpy(float)
        for model,column in SECONDARY.items():
            ranks=lexicographic_rank(primary,day[column])
            frame.loc[day.index,f'{model}_score']=ranks
            sort=np.argsort(primary)
            starts=np.r_[0,np.flatnonzero(np.diff(primary[sort]))+1]
            assert (np.minimum.reduceat(ranks[sort],starts)[1:] > np.maximum.reduceat(ranks[sort],starts)[:-1]).all()
    return frame


def selection_metrics(frame):
    """Validation metrics on full stock cross-sections; one common primary model."""
    primary_metrics=rank_metrics(frame.assign(raw_score=frame[PRIMARY],hierarchical_score=frame[PRIMARY]))
    result={'Commodity_Mean_RankIC':primary_metrics['raw_Mean_RankIC'],
            'Commodity_RankICIR':primary_metrics['raw_RankICIR'],
            'Commodity_valid_dates':primary_metrics['raw_valid_dates']}
    models=('Commodity',*SECONDARY)
    ranks=rank_columns(frame,models=models)
    decomposition=[]
    for year,panel in ranks.groupby(ranks.prediction_date.dt.year):
        decomposition.append(rank_decomposition(panel,year,models=models))
    parts=pd.concat(decomposition,ignore_index=True)
    for model,g in parts.groupby('model'):
        result[f'{model}_between_contribution']=float(g.between_RankIC_contribution.mean())
        result[f'{model}_between_correlation']=float(g.between_group_correlation.mean())
        result[f'{model}_within_contribution']=float(g.within_RankIC_contribution.mean())
    for model in SECONDARY:
        row=rank_metrics(frame.assign(raw_score=frame[SECONDARY[model]],hierarchical_score=frame[f'{model}_score']))
        for field in ('Mean_RankIC','RankICIR','Top5_excess','Top10_excess'):
            result[f'{model}_{field}']=row[f'hierarchical_{field}']
    return result


class CommodityLSTMTrainer:
    def __init__(self,data,directory,config=None):
        self.data,self.directory=data,Path(directory)
        self.config=dict(config if config is not None else yaml.safe_load(DEFAULT_CONFIG.read_text())['training'])
        if self.config['loss']!='mse' or self.config['optimizer']!='adamw':
            raise ValueError('Expected MSE and AdamW')
        self.device=select_device(self.config['device'])
        seed_everything(self.config['seed'])
        self.model=CommodityStateLSTM(self.config['dropout']).to(self.device)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=self.config['learning_rate'],
                                         weight_decay=self.config['weight_decay'])
        self.history=[]
        self.completed_epoch=0

    def _batch(self,batch):
        inputs={key:batch[key].to(self.device) for key in self.model.fields}
        score=self.model(inputs).reshape(-1)
        target=batch['target'].to(self.device)
        count=batch['weight'].to(self.device)
        variance=batch['within_variance'].to(self.device)
        if score.shape!=target.shape or not torch.isfinite(score).all() or not torch.isfinite(target).all() or not count.gt(0).all():
            raise ValueError('Invalid scores or weighted labels')
        return score,target,count,variance

    def optimize_batch(self,batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        score,target,count,variance=self._batch(batch)
        # Variance is a constant independent of the model: include it for the actual stock-level MSE.
        loss=weighted_group_mse(score,target,count,variance)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        gradients=[p.grad for p in self.model.parameters()]
        if any(g is None for g in gradients) or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
            raise ValueError('Missing or nonfinite gradient')
        nn.utils.clip_grad_norm_(self.model.parameters(),self.config['gradient_clip_norm'],error_if_nonfinite=True)
        self.optimizer.step()
        return float(loss.detach().cpu())

    @torch.no_grad()
    def predict(self,loader):
        self.model.eval()
        scores=np.empty(len(loader.dataset),dtype=float)
        seen=np.zeros(len(scores),bool)
        for batch in loader:
            score,_,_,_=self._batch(batch)
            indexes=batch['sample_index'].numpy()
            if len(np.unique(indexes))!=len(indexes) or seen[indexes].any():
                raise ValueError('Duplicate evaluation group/date')
            scores[indexes]=score.cpu().numpy()
            seen[indexes]=True
        if not seen.all():
            raise ValueError('Incomplete group/date prediction')
        group_scores=loader.dataset.samples_frame[['sequence_index']].assign(Commodity_score=scores)
        return hierarchical_rankings(loader.dataset.stock_frame,group_scores)

    def train_epoch(self,train,validation,epoch,train_eval=None):
        if train.dataset.split!='train' or validation.dataset.split!='validation':
            raise ValueError('Only train and validation are allowed in training')
        if train_eval is not None and train_eval.dataset.split!='train':
            raise ValueError('Training MSE must use train')
        seed_everything(self.config['seed']+epoch)
        train.generator.manual_seed(self.config['seed']+epoch)
        for batch in train:
            self.optimize_batch(batch)
        train_frame=self.predict(train if train_eval is None else train_eval)
        val_frame=self.predict(validation)
        return {'epoch':epoch,'Train_MSE':float(np.mean((train_frame[PRIMARY]-train_frame[TARGET])**2)),
                'Validation_MSE':float(np.mean((val_frame[PRIMARY]-val_frame[TARGET])**2)),
                **selection_metrics(val_frame)}

    def checkpoint_path(self,epoch):
        return self.directory/f'epoch_{epoch:03d}.pt'

    def save_checkpoint(self,epoch):
        self.directory.mkdir(parents=True,exist_ok=True)
        path=self.checkpoint_path(epoch)
        if path.exists():
            raise FileExistsError(path)
        temp=path.with_suffix('.tmp')
        torch.save({'epoch':epoch,'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),
                    'config':self.config,'dataset_manifest_sha256':hash_file(self.data.root/'manifest.json'),
                    'history':self.history},temp)
        os.replace(temp,path)

    def load_checkpoint(self,epoch):
        state=torch.load(self.checkpoint_path(epoch),map_location=self.device,weights_only=True)
        if state['epoch']!=epoch or state['dataset_manifest_sha256']!=hash_file(self.data.root/'manifest.json'):
            raise ValueError('Checkpoint data or epoch mismatch')
        if {k:v for k,v in state['config'].items() if k!='device'}!={k:v for k,v in self.config.items() if k!='device'}:
            raise ValueError('Checkpoint config mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.history=state['history']
        self.completed_epoch=epoch

    def fit(self):
        """Only explicit calls run training; no checkpoint selection policy is pre-imposed."""
        train=make_loader(self.data,'train',self.config)
        train_eval=make_loader(self.data,'train',self.config,evaluation=True)
        val=make_loader(self.data,'validation',self.config,evaluation=True)
        for epoch in range(self.completed_epoch+1,self.config['max_epochs']+1):
            if self.checkpoint_path(epoch).exists():
                raise FileExistsError(self.checkpoint_path(epoch))
            row=self.train_epoch(train,val,epoch,train_eval)
            self.history.append(row)
            self.save_checkpoint(epoch)
            self.completed_epoch=epoch
            pd.DataFrame(self.history).to_csv(self.directory/'history.csv',index=False)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        return self.history

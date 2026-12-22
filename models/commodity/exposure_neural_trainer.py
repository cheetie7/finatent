"""Fixed-epoch neural training with full-cross-section evaluation and checkpoint inference."""
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from scipy.stats import rankdata
import yaml

from data.commodity.exposure_neural_dataset import ExposureNeuralData, TARGET
from data.commodity.exposure_hierarchical_ranking import lexicographic_rank
from data.commodity.exposure_lightgbm_experiment import top_mean_with_ties
from data.commodity.exposure_single_factor_analysis import correlation, MIN_STOCKS
from models.commodity.exposure_neural import create_model
from models.commodity.trainer import seed_everything

DEFAULT_CONFIG = Path('config/exposure_neural.yaml')


def select_device(device):
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    result = torch.device(device)
    if result.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    if result.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    return result


def make_loader(data, split, config, evaluation=False):
    return DataLoader(data.dataset(split), batch_size=config.get('evaluation_batch_size',config['batch_size']) if evaluation else config['batch_size'], shuffle=split=='train' and not evaluation,
                      num_workers=config['num_workers'], generator=torch.Generator().manual_seed(config['seed']),
                      drop_last=False)


def hierarchical_predictions(frame, raw_scores):
    """Only the secondary key is provided by the neural model."""
    result = frame.copy().reset_index(drop=True)
    result['raw_score'] = np.asarray(raw_scores, dtype=float).reshape(-1)
    if not np.isfinite(result.raw_score).all():
        raise ValueError('Nonfinite individual-stock predictions')
    if not result.groupby(['prediction_date','group']).M4_score.nunique().eq(1).all():
        raise ValueError('Frozen M4 score must be constant within each mapping combination')
    primary = result.M4_score.to_numpy(float)
    secondary = result.raw_score.to_numpy(float)
    ranked = np.empty(len(result))
    for indexes in result.groupby('prediction_date',sort=True).indices.values():
        a, b = primary[indexes], secondary[indexes]
        ranks = lexicographic_rank(a,b)
        ranked[indexes] = ranks
        order = np.argsort(a)
        sorted_a, sorted_ranks = a[order], ranks[order]
        starts = np.r_[0,np.flatnonzero(np.diff(sorted_a))+1]
        if (np.minimum.reduceat(sorted_ranks,starts)[1:] <= np.maximum.reduceat(sorted_ranks,starts)[:-1]).any():
            raise AssertionError('M4 priority was changed')
    result['hierarchical_score'] = ranked
    return result


def rank_metrics(frame):
    """Dates receive equal weight, with fractional Top-K ties and average rank."""
    returns = frame.forward_return_60.to_numpy(float)
    raw = frame.raw_score.to_numpy(float)
    hierarchical = frame.hierarchical_score.to_numpy(float)
    rows = []
    for indexes in frame.groupby('prediction_date',sort=True).indices.values():
        y = returns[indexes]
        pool = y.mean()
        y_rank = rankdata(y)
        row = {}
        for scores,label in ((raw,'raw'),(hierarchical,'hierarchical')):
            x = scores[indexes]
            row[f'{label}_IC'] = correlation(x,y) if len(y)>=MIN_STOCKS else np.nan
            row[f'{label}_RankIC'] = correlation(rankdata(x),y_rank) if len(y)>=MIN_STOCKS else np.nan
            for k in (5,10):
                value = top_mean_with_ties(x,y,k)[0]
                row[f'{label}_Top{k}'] = value
                row[f'{label}_Top{k}_excess'] = value-pool
        rows.append(row)
    daily = pd.DataFrame(rows)
    metrics = {}
    for label in ('raw','hierarchical'):
        valid = daily[f'{label}_RankIC'].dropna()
        mean,std = valid.mean(),valid.std(ddof=1)
        metrics[f'{label}_Mean_IC'] = float(daily[f'{label}_IC'].mean())
        metrics[f'{label}_Mean_RankIC'] = float(mean)
        metrics[f'{label}_RankICIR'] = float(mean/std) if pd.notna(std) and std>1e-12 else np.nan
        metrics[f'{label}_RankIC_positive_rate'] = float(valid.gt(0).mean())
        metrics[f'{label}_valid_dates'] = len(valid)
        for k in (5,10):
            metrics[f'{label}_Top{k}'] = float(daily[f'{label}_Top{k}'].mean())
            metrics[f'{label}_Top{k}_excess'] = float(daily[f'{label}_Top{k}_excess'].mean())
            metrics[f'{label}_Top{k}_win_rate'] = float(daily[f'{label}_Top{k}_excess'].gt(0).mean())
    return metrics


class NeuralRankTrainer:
    def __init__(self, data, name, directory, config=None):
        self.data, self.name, self.directory = data,name,Path(directory)
        self.config = dict(config if config is not None else yaml.safe_load(DEFAULT_CONFIG.read_text())['training'])
        if self.config['loss']!='mse' or self.config['optimizer']!='adamw':
            raise ValueError('Expected MSE and AdamW')
        self.device = select_device(self.config['device'])
        seed_everything(self.config['seed'])
        self.model = create_model(name,self.config['dropout']).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(),lr=self.config['learning_rate'],
                                           weight_decay=self.config['weight_decay'])
        self.loss = nn.MSELoss()
        self.history = []
        self.completed_epoch = 0

    def _batch(self,batch):
        inputs = {k:batch[k].to(self.device) for k in self.model.fields}
        target = batch['target'].to(self.device,dtype=torch.float32).reshape(-1,1)
        score = self.model(inputs)
        if score.shape!=target.shape or not torch.isfinite(score).all() or not torch.isfinite(target).all():
            raise ValueError('Invalid model score or target')
        return score,target

    def optimize_batch(self,batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        score,target = self._batch(batch)
        loss = self.loss(score,target)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        gradients = [p.grad for p in self.model.parameters()]
        if any(g is None for g in gradients) or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
            raise ValueError('Missing or nonfinite gradient')
        nn.utils.clip_grad_norm_(self.model.parameters(),self.config['gradient_clip_norm'],error_if_nonfinite=True)
        self.optimizer.step()
        return float(loss.detach().cpu())

    @torch.no_grad()
    def predict(self,loader):
        self.model.eval()
        scores = np.empty(len(loader.dataset),dtype=float)
        seen = np.zeros(len(scores),dtype=bool)
        for batch in loader:
            score,_ = self._batch(batch)
            indices = batch['sample_index'].numpy()
            if len(np.unique(indices))!=len(indices) or seen[indices].any():
                raise ValueError('Duplicate sample in evaluation loader')
            seen[indices]=True
            scores[indices]=score.detach().cpu().numpy().reshape(-1)
        if not seen.all():
            raise ValueError('Evaluation loader omitted samples')
        frame = loader.dataset.samples_frame
        return hierarchical_predictions(frame[['stock_id','prediction_date','label_end_date','forward_return_60',TARGET,'group','M4_score']],scores)

    def train_epoch(self, train_loader, validation_loader, epoch, train_eval_loader=None):
        if train_loader.dataset.split!='train' or validation_loader.dataset.split!='validation':
            raise ValueError('Training requires train and validation only')
        seed_everything(self.config['seed']+epoch)
        train_loader.generator.manual_seed(self.config['seed']+epoch)
        losses = []
        for batch in train_loader:
            losses.append((self.optimize_batch(batch),len(batch['target'])))
        if train_eval_loader is not None and train_eval_loader.dataset.split!='train':
            raise ValueError('Training evaluation must use the training split')
        train_pred = self.predict(train_eval_loader if train_eval_loader is not None else train_loader)
        pred = self.predict(validation_loader)
        train_mse = float(np.mean((train_pred.raw_score-train_pred[TARGET])**2))
        mse = float(np.mean((pred.raw_score-pred[TARGET])**2))
        return {'epoch':epoch,'Train_MSE':train_mse,'Validation_MSE':mse,'Generalization_Gap':mse-train_mse,
                'optimization_MSE':float(np.average([v for v,n in losses],weights=[n for v,n in losses])),
                **{f'train_{k}':v for k,v in rank_metrics(train_pred).items()},**rank_metrics(pred)}

    def checkpoint_path(self,epoch):
        return self.directory/f'epoch_{epoch:03d}.pt'

    def save_checkpoint(self,epoch):
        self.directory.mkdir(parents=True,exist_ok=True)
        path = self.checkpoint_path(epoch)
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix('.tmp')
        state = {'model_name':self.name,'epoch':epoch,'model':self.model.state_dict(),
                 'optimizer':self.optimizer.state_dict(),'config':self.config,
                 'preprocessing':self.data.preprocessing_state(),'history':self.history}
        torch.save(state,temporary)
        os.replace(temporary,path)

    def load_checkpoint(self,epoch):
        state = torch.load(self.checkpoint_path(epoch),map_location=self.device,weights_only=True)
        if state['model_name']!=self.name or state['epoch']!=epoch or state['preprocessing']!=self.data.preprocessing_state():
            raise ValueError('Checkpoint differs from frozen dataset or requested epoch')
        left = {k:v for k,v in state['config'].items() if k!='device'}
        right = {k:v for k,v in self.config.items() if k!='device'}
        if left!=right:
            raise ValueError('Checkpoint configuration mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.history = state['history']
        self.completed_epoch = epoch

    def infer_epoch(self,epoch,loader):
        self.load_checkpoint(epoch)
        return self.predict(loader)

    def fit(self):
        """Caller explicitly starts a fixed-epoch run; all checkpoints are preserved."""
        next_epoch = self.completed_epoch+1
        if next_epoch <= self.config['max_epochs'] and self.checkpoint_path(next_epoch).exists():
            raise FileExistsError(f'Existing checkpoint {self.checkpoint_path(next_epoch)}; load it explicitly before continuing')
        train = make_loader(self.data,'train',self.config)
        train_eval = make_loader(self.data,'train',self.config,evaluation=True)
        validation = make_loader(self.data,'validation',self.config,evaluation=True)
        for epoch in range(self.completed_epoch+1,self.config['max_epochs']+1):
            metrics = self.train_epoch(train,validation,epoch,train_eval)
            self.history.append(metrics)
            self.save_checkpoint(epoch)
            self.completed_epoch = epoch
            pd.DataFrame(self.history).to_csv(self.directory/'history.csv',index=False)
            print(f"{self.name} epoch {epoch:03d}: train MSE={metrics['Train_MSE']:.6f}, val MSE={metrics['Validation_MSE']:.6f}, raw RankIC={metrics['raw_Mean_RankIC']:.6f}, hierarchical RankIC={metrics['hierarchical_Mean_RankIC']:.6f}",flush=True)
        return self.history

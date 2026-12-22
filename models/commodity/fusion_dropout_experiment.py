"""Fusion-only dropout ablation, fixed Commodity h=8 and 60-session common samples."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.commodity.capacity_experiment import (ROOT as CAPACITY_ROOT, BASELINE, FULL, KEYS, METRICS,
    make_config as capacity_config, evaluate, eval_loader)
from models.commodity.horizon_ablation import prepare, sha
from models.commodity.model import parameter_count
from models.commodity.round1 import CONFIG, atomic_csv, atomic_text, loaders, finish
from models.commodity.runner import read_config
from models.commodity.trainer import Trainer

ROOT = Path('experiments/commodity_v2/fusion_dropout_common_seed42')
LEVELS = ('M5','0.0','0.1','0.2','0.3','0.5')
DISPLAY = {'M5':'M5 (no Commodity)', **{p:f'Dropout={p}' for p in LEVELS[1:]}}


def config_for(base, level, root):
    cfg = capacity_config(base,0 if level=='M5' else 8,CAPACITY_ROOT)
    if level not in ('M5','0.0'):
        cfg['fusion_dropout'] = float(level)
        cfg['output_dir'] = str(root/f'dropout_{level}')
    return cfg


def verify_reused(base, labels):
    identity=json.loads((CAPACITY_ROOT/'experiment_identity.json').read_text())
    assert identity['base_config']==base and identity['horizon']==60 and identity['sample_mode']=='common'
    assert identity['dataset_manifest_sha256']==sha(Path(base['dataset_root'])/'manifest.json')
    assert identity['multi_manifest_sha256']==sha(Path(config_for(base,'0.0',ROOT)['multi_horizon_root'])/'manifest.json')
    sources={}
    for commodity in base['commodities']:
        for level,size in [('M5',0),('0.0',8)]:
            directory=CAPACITY_ROOT/f'hidden_{size}'/commodity
            result=json.loads((directory/'capacity_result.json').read_text())
            checkpoint=Path(result['Checkpoint']);assert sha(checkpoint)==result['Checkpoint SHA256']
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            cfg=config_for(base,level,ROOT)
            assert state['config']==cfg==json.loads((directory/'resolved_config.json').read_text())
            assert state['model_name']==(BASELINE if level=='M5' else FULL) and state['commodity']==commodity
            assert cfg.get('fusion_dropout',0.0)==0 and cfg['prediction_horizon']==60 and cfg['sample_mode']=='common'
            history=pd.read_csv(checkpoint.parent/'training_log.csv')
            assert state['epoch']==state['best_epoch']==result['Best Epoch']==int(history.loc[history.validation_mae.idxmin(),'epoch'])
            assert len(history)==cfg['training']['epochs'] or history.stale_epochs.iloc[-1]==cfg['training']['patience']
            assert np.allclose(history.learning_rate,cfg['training']['learning_rate'],rtol=0,atol=1e-15)
            for split in ('train','validation'):
                saved=pd.read_parquet(directory/f'{split}_best_predictions.parquet').sort_values(KEYS).reset_index(drop=True)
                expected=labels[labels.prediction_horizon.eq(60)&labels.commodity.eq(commodity)&labels.split.eq(split)].sort_values(KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(saved[KEYS],expected[KEYS],check_dtype=False)
                np.testing.assert_array_equal(saved.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
            sources[(commodity,level)]=checkpoint.parent
    print('Verified 16 reused checkpoints, configurations, dataset hashes and train/validation keys and labels.',flush=True)
    return sources


def weights_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def order_hash(indices):
    return hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()


def expected_orders(train, cfg):
    loader=DataLoader(range(len(train.dataset)),batch_size=cfg['batch_size'],shuffle=True,
        generator=torch.Generator(),num_workers=0,drop_last=False)
    result={}
    for epoch in range(1,cfg['epochs']+1):
        loader.generator.manual_seed(cfg['seed']+epoch)
        indices=torch.cat(list(loader)).numpy()
        assert len(indices)==len(train.dataset) and len(np.unique(indices))==len(indices)
        result[epoch]=order_hash(indices)
    return result


class RecordOrder:
    def __init__(self, collate):
        self.collate=collate
        self.indices=[]

    def __call__(self, indices):
        self.indices.extend(indices)
        return self.collate(indices)


class AuditedTrainer(Trainer):
    def train_epoch(self, loader, epoch):
        loader.collate_fn.indices.clear()
        metrics=super().train_epoch(loader,epoch)
        indices=loader.collate_fn.indices
        assert len(indices)==len(loader.dataset)
        digest=order_hash(indices)
        assert digest==self.reference_orders[epoch], (self.commodity,epoch,'shuffle mismatch')
        path=self.directory/'epoch_order.csv'
        existing=pd.read_csv(path).set_index('epoch')['sha256'].to_dict() if path.exists() else {}
        if epoch in existing:assert existing[epoch]==digest
        existing[epoch]=digest
        atomic_csv(pd.DataFrame([{'epoch':e,'sha256':d,'observed':True} for e,d in sorted(existing.items())]),path)
        return metrics


def evaluation(trainer, train, validation, source, out, level, reference, initial_hash, reused):
    state=torch.load(source/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    assert state['config']==trainer.config and state['epoch']==state['best_epoch']
    trainer.model.load_state_dict(state['model_state_dict'],strict=True)
    history=pd.read_csv(source/'training_log.csv')
    best=int(state['epoch']);assert best==int(history.loc[history.validation_mae.idxmin(),'epoch'])
    if 'train_mae' not in history:history['train_mae']=np.nan
    history['Commodity']=trainer.commodity;history['Level']=level;history['Reused']=reused
    history['Train MAE Available']=history.train_mae.notna()
    atomic_csv(history,out/'epoch_metrics.csv')
    if reused:
        atomic_csv(pd.DataFrame([{'epoch':e,'sha256':reference[e],'observed':False} for e in history.epoch]),out/'epoch_order.csv')
    order=pd.read_csv(out/'epoch_order.csv')
    assert list(order.epoch)==list(history.epoch) and all(reference[e]==d for e,d in zip(order.epoch,order.sha256))
    train_pred,train_stats=evaluate(trainer,eval_loader(train.dataset,trainer.cfg['batch_size']))
    val_pred,val_stats=evaluate(trainer,eval_loader(validation.dataset,trainer.cfg['batch_size']))
    row=history.loc[history.epoch.eq(best)].iloc[0]
    assert np.isclose(val_stats['MAE'],row.validation_mae,atol=1e-6,rtol=1e-5)
    for split,frame,loader in [('train',train_pred,train),('validation',val_pred,validation)]:
        expected=loader.dataset.source.samples_frame.copy();expected.trade_date=expected.trade_date.map(str)
        pd.testing.assert_frame_equal(frame[KEYS].reset_index(drop=True),expected[KEYS].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(frame.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
        frame.to_parquet(out/f'{split}_best_predictions.parquet',index=False)
    result={'Commodity':trainer.commodity,'Level':level,'Model':DISPLAY[level],
        'Fusion Dropout':None if level=='M5' else float(level),'Reused':reused,'Parameters':parameter_count(trainer.model),
        'Best Epoch':best,'Completed Epochs':int(history.epoch.max()),'Best Epoch Online Train MSE':float(row.train_mse),
        'Best Epoch Online Train MAE':float(row.train_mae) if pd.notna(row.train_mae) else None,
        'Generalization Gap':val_stats['MSE']-train_stats['MSE'],'Validation / Train MSE':val_stats['MSE']/train_stats['MSE'],
        'Checkpoint':str(source/'best_checkpoint.pt'),'Checkpoint SHA256':sha(source/'best_checkpoint.pt'),
        'Initial Weights SHA256':initial_hash,'Initial Weights Reconstructed':reused}
    for split,metrics in [('Train',train_stats),('Validation',val_stats)]:
        for metric,value in metrics.items():result[f'{split} {metric}']=value
    atomic_text(out/'dropout_result.json',json.dumps(result,indent=2,allow_nan=False))
    print(f'RESULT {trainer.commodity} {level} best={best} train_eval_mse={train_stats["MSE"]:.6f} val_mse={val_stats["MSE"]:.6f}',flush=True)


def collect(root, commodities):
    results=[]; histories=[]
    for commodity in commodities:
        for level in LEVELS:
            d=root/f'dropout_{level}'/commodity
            if not (d/'dropout_result.json').exists():continue
            r=json.loads((d/'dropout_result.json').read_text());assert sha(r['Checkpoint'])==r['Checkpoint SHA256']
            results.append(r);histories.append(pd.read_csv(d/'epoch_metrics.csv',dtype={'Level':str}))
    table=pd.DataFrame(results);history=pd.concat(histories,ignore_index=True)
    for level,name in [('M5','MSE Gain vs M5 (%)'),('0.0','MSE Gain vs Dropout=0 (%)')]:
        baseline=table[table.Level.eq(level)].set_index('Commodity')['Validation MSE']
        table[name]=100*(1-table['Validation MSE']/table.Commodity.map(baseline))
    atomic_csv(table,root/'all_experiments.csv');atomic_csv(history,root/'all_epoch_metrics.csv')
    metrics=[f'{split} {m}' for split in ('Train','Validation') for m in METRICS]+['Generalization Gap','Validation / Train MSE','Best Epoch','Parameters','MSE Gain vs M5 (%)','MSE Gain vs Dropout=0 (%)']
    rows=[]
    for level in LEVELS:
        group=table[table.Level.eq(level)]
        if group.empty:continue
        row={'Level':level,'Model':DISPLAY[level],'Commodities':len(group)}
        for metric in metrics:
            x=pd.to_numeric(group[metric],errors='coerce');row[metric]=x.mean();row[f'{metric} Commodities']=x.count()
        rows.append(row)
    atomic_csv(pd.DataFrame(rows),root/'equal_weight_metrics.csv')
    for metric,filename in [('Validation MSE','validation_mse_by_commodity.csv'),('Generalization Gap','generalization_gap_by_commodity.csv'),('Validation / Train MSE','validation_train_ratio_by_commodity.csv'),('MSE Gain vs M5 (%)','mse_gain_vs_m5.csv'),('MSE Gain vs Dropout=0 (%)','mse_gain_vs_dropout0.csv')]:
        table.pivot(index='Commodity',columns='Level',values=metric).reindex(columns=LEVELS).to_csv(root/filename)
    return table,history


def charts(root,table,history,commodities):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(zip(LEVELS,['#888888','#6a4c93','#3275a8','#25816b','#d48839','#ba4c53']))
    for metric,filename in [('train_mse','train_mse_curves.png'),('validation_mse','validation_mse_curves.png'),('train_mae','train_mae_curves.png'),('validation_mae','validation_mae_curves.png')]:
        fig,axes=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
        for ax,commodity in zip(axes.flat,commodities):
            for level in LEVELS:
                g=history[(history.Commodity==commodity)&(history.Level==level)].sort_values('epoch')
                if g[metric].notna().any():ax.plot(g.epoch,g[metric],color=colors[level],label=DISPLAY[level],linewidth=1.5)
            ax.set_title(commodity);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=6)
        fig.suptitle(metric.replace('_',' ').upper()+(' (M5 historical epoch Train MAE unavailable)' if metric=='train_mae' else ''))
        fig.savefig(root/filename,dpi=160);plt.close(fig)
    means=table.groupby('Level').mean(numeric_only=True).reindex(LEVELS)
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,metric,title in zip(axes.flat,['Generalization Gap','Validation / Train MSE','MSE Gain vs M5 (%)','MSE Gain vs Dropout=0 (%)'],['Validation MSE − train MSE','Validation MSE / train MSE','MSE gain vs M5 (%)','MSE gain vs dropout=0 (%)']):
        ax.bar(range(len(LEVELS)),means[metric],color=[colors[p] for p in LEVELS]);ax.set_xticks(range(len(LEVELS)),LEVELS);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.axhline(1 if metric=='Validation / Train MSE' else 0,color='#444444',linewidth=.8)
    fig.suptitle('Fusion Dropout | equal-weight mean across eight commodities | seed 42');fig.savefig(root/'generalization_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for ax,metric,title in [(axes[0],'train_mse','Copper: online train MSE'),(axes[1],'validation_mse','Copper: validation MSE')]:
        for level in LEVELS:
            g=history[(history.Commodity=='copper')&(history.Level==level)].sort_values('epoch')
            ax.plot(g.epoch,g[metric],label=DISPLAY[level],color=colors[level]);best=table[(table.Commodity=='copper')&(table.Level==level)]['Best Epoch'].iloc[0]
            ax.scatter([best],g.loc[g.epoch.eq(best),metric],color=colors[level],s=25)
        ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(root/'copper_loss_curves.png',dpi=160);plt.close(fig)


def run(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('Mac MPS GPU required; CPU fallback disabled')
        torch.set_num_threads(2)
        base=read_config(CONFIG);assert base['training']['seed']==42 and base['training']['device']=='mps'
        dataset=prepare(base);sources=verify_reused(base,dataset)
        identity={'base_config':base,'levels':list(LEVELS),'horizon':60,'sample_mode':'common','prior_capacity_root':str(CAPACITY_ROOT),
            'dataset_manifest_sha256':sha(Path(base['dataset_root'])/'manifest.json'),
            'multi_manifest_sha256':sha(Path(config_for(base,'0.0',root)['multi_horizon_root'])/'manifest.json'),
            'seed':42,'commodity_hidden_size':8,'initial_weight_hash_and_epoch_shuffle_audit':True}
        path=root/'experiment_identity.json'
        if path.exists():assert json.loads(path.read_text())==identity
        else:atomic_text(path,json.dumps(identity,indent=2))
        for commodity in base['commodities']:
            train,validation=loaders(config_for(base,'0.0',root),commodity)
            reference=expected_orders(train,base['training'])
            train.collate_fn=RecordOrder(train.collate_fn)
            init_hash=None
            for level in LEVELS:
                out=root/f'dropout_{level}'/commodity;out.mkdir(parents=True,exist_ok=True)
                cfg=config_for(base,level,root);name=BASELINE if level=='M5' else FULL
                trainer=AuditedTrainer(cfg,commodity,name,out)
                trainer.reference_orders=reference
                digest=weights_hash(trainer.model)
                if level=='0.0':init_hash=digest
                elif level!='M5':assert digest==init_hash, (commodity,level,'initial weights differ')
                if (out/'dropout_result.json').exists():
                    assert json.loads((out/'dropout_result.json').read_text())['Initial Weights SHA256']==digest
                    print(f'SKIP {commodity} {level}',flush=True);continue
                reused=level in ('M5','0.0')
                atomic_text(out/'resolved_config.json',json.dumps(cfg,indent=2))
                if reused:source=sources[(commodity,level)]
                else:
                    source=out
                    if (out/'last_checkpoint.pt').exists():trainer.resume(out/'last_checkpoint.pt')
                    print(f'TRAIN {commodity} p={level} | {len(train.dataset)} train; {len(validation.dataset)} val | params={parameter_count(trainer.model)}',flush=True)
                    trainer.fit(train,validation);finish(trainer,validation,out)
                evaluation(trainer,train,validation,source,out,level,reference,digest,reused)
                table,history=collect(root,base['commodities']);print(f'PROGRESS {len(table)}/48 evaluated',flush=True)
                del trainer;torch.mps.empty_cache()
        table,history=collect(root,base['commodities'])
        assert len(table)==48 and table.Reused.sum()==16 and table.groupby('Level').Commodity.nunique().eq(8).all()
        assert table[table.Level.ne('M5')].groupby('Commodity')['Initial Weights SHA256'].nunique().eq(1).all()
        charts(root,table,history,base['commodities'])
        print(pd.read_csv(root/'equal_weight_metrics.csv').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT)
    args=parser.parse_args();run(args.output_dir)

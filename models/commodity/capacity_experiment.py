"""Run the 60-session common-sample Commodity LSTM capacity experiment on MPS."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.commodity.horizon_ablation import horizon_config, prepare, sha
from models.commodity.model import parameter_count
from models.commodity.round1 import CONFIG, atomic_csv, atomic_text, loaders, finish
from models.commodity.runner import read_config
from models.commodity.trainer import Trainer
from models.commodity.analyze_round1 import errors

PREVIOUS = Path('experiments/commodity_v2/horizon_ablation_common_seed42')
ROOT = Path('experiments/commodity_v2/commodity_capacity_common_seed42')
SIZES = (0,4,8,16,32)
BASELINE = 'stock_factor_fundamental'
FULL = 'full_model'
KEYS = ['commodity','trade_date','ticker']
METRICS = ['MAE','MSE','RMSE','Mean RankIC','RankICIR','Industry Pearson']
DISPLAY = {0:'M5 (no Commodity)',4:'Full h=4',8:'Full h=8',16:'Full h=16',32:'Full h=32'}


def make_config(base, size, root):
    config = horizon_config(base,60,PREVIOUS)
    if size in (0,32):
        return config
    config['encoders']['commodity']['hidden_size'] = size
    config['output_dir'] = str(root/f'hidden_{size}')
    return config


def verify_prior(base, labels):
    identity = json.loads((PREVIOUS/'experiment_identity.json').read_text())
    assert identity['base_config'] == base and identity['seed'] == 42
    assert identity['sample_mode'] == 'common' and 60 in identity['horizons']
    assert all(sha(p)==digest for p,digest in identity['multi_dataset_hashes'].items())
    config = make_config(base,32,ROOT)
    for commodity in config['commodities']:
        expected = labels[labels.prediction_horizon.eq(60)&labels.commodity.eq(commodity)&labels.split.eq('validation')].sort_values(KEYS)
        for model in (BASELINE,FULL):
            directory = PREVIOUS/'horizon_60'/commodity/model
            state = torch.load(directory/'best_checkpoint.pt',map_location='cpu',weights_only=True)
            history = pd.read_csv(directory/'training_log.csv')
            completion = json.loads((directory/'completion.json').read_text())
            assert state['config']==config==json.loads((directory/'resolved_config.json').read_text())
            assert (state['commodity'],state['model_name'])==(commodity,model)
            assert state['epoch']==state['best_epoch']==completion['Best Epoch']==int(history.loc[history.validation_mae.idxmin(),'epoch'])
            assert len(history)==config['training']['epochs'] or history.stale_epochs.iloc[-1]==config['training']['patience']
            assert np.allclose(history.learning_rate,config['training']['learning_rate'],rtol=0,atol=1e-15)
            assert np.allclose(history.next_learning_rate,config['training']['learning_rate'],rtol=0,atol=1e-15)
            saved = pd.read_parquet(directory/'validation_predictions.parquet').sort_values(KEYS)
            pd.testing.assert_frame_equal(saved[KEYS].reset_index(drop=True),expected[KEYS].reset_index(drop=True),check_dtype=False)
            np.testing.assert_array_equal(saved.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
    print('Verified 16 existing checkpoints: configuration, frozen dataset, validation keys/labels and best epochs.',flush=True)


def eval_loader(source, batch_size):
    return DataLoader(source,batch_size=batch_size,shuffle=False,collate_fn=source.collate,num_workers=0,drop_last=False)


def evaluate(trainer, loader):
    frame, metrics = trainer.evaluate(loader)
    mae,mse,rmse = errors(frame.prediction,frame.label)
    daily = frame.groupby('trade_date')[['prediction','label']].mean()
    pearson = daily.prediction.corr(daily.label)
    assert len(frame)==len(loader.dataset) and np.isfinite(frame[['prediction','label']]).all().all()
    return frame,{'MAE':mae,'MSE':mse,'RMSE':rmse,'Mean RankIC':metrics['mean_rank_ic'],
        'RankICIR':metrics['rank_ic_ir'],'Industry Pearson':float(pearson) if pd.notna(pearson) else None,
        'Valid RankIC Dates':metrics['valid_dates'],'Samples':len(frame)}


def evaluate_run(trainer, train, validation, source, out, size, reused):
    state = torch.load(source/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    assert state['config']==trainer.config and state['epoch']==state['best_epoch']
    trainer.model.load_state_dict(state['model_state_dict'])
    history = pd.read_csv(source/'training_log.csv')
    best = int(state['epoch'])
    assert best == int(history.loc[history.validation_mae.idxmin(),'epoch'])
    row = history.loc[history.epoch.eq(best)].iloc[0]
    train_pred,train_stats = evaluate(trainer,eval_loader(train.dataset,trainer.cfg['batch_size']))
    val_pred,val_stats = evaluate(trainer,eval_loader(validation.dataset,trainer.cfg['batch_size']))
    assert np.isclose(val_stats['MAE'],row.validation_mae,atol=1e-6,rtol=1e-5)
    for split,frame,loader in [('train',train_pred,train),('validation',val_pred,validation)]:
        expected=loader.dataset.source.samples_frame.copy()
        expected.trade_date=expected.trade_date.map(str)
        pd.testing.assert_frame_equal(frame[KEYS].reset_index(drop=True),expected[KEYS].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(frame.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
        frame.to_parquet(out/f'{split}_best_predictions.parquet',index=False)
    if 'train_mae' not in history:
        history['train_mae']=np.nan
    history['Commodity']=trainer.commodity;history['Hidden Size']=size;history['Reused']=reused
    history['Train MAE Available']=history.train_mae.notna()
    atomic_csv(history,out/'epoch_metrics.csv')
    encoder = trainer.model.encoders['commodity'] if 'commodity' in trainer.model.encoders else None
    result = {'Commodity':trainer.commodity,'Hidden Size':size,'Model':DISPLAY[size],'Reused':reused,
        'Best Epoch':best,'Completed Epochs':int(history.epoch.max()),'Parameters':parameter_count(trainer.model),
        'Commodity Parameters':parameter_count(encoder) if encoder is not None else 0,
        'Best Epoch Online Train MSE':float(row.train_mse),
        'Best Epoch Online Train MAE':float(row.train_mae) if 'train_mae' in row and pd.notna(row.train_mae) else None,
        'Generalization Gap':val_stats['MSE']-train_stats['MSE'],
        'Validation / Train MSE':val_stats['MSE']/train_stats['MSE'],
        'Checkpoint':str(source/'best_checkpoint.pt'),'Checkpoint SHA256':sha(source/'best_checkpoint.pt')}
    for prefix,stats in [('Train',train_stats),('Validation',val_stats)]:
        for metric,value in stats.items():result[f'{prefix} {metric}']=value
    atomic_text(out/'capacity_result.json',json.dumps(result,indent=2,allow_nan=False))
    print(f"RESULT {trainer.commodity} h={size} best={best} train_eval_mse={train_stats['MSE']:.6f} val_mse={val_stats['MSE']:.6f}",flush=True)
    return result


def collect(root, commodities):
    results=[]; histories=[]
    for commodity in commodities:
        for size in SIZES:
            d=root/f'hidden_{size}'/commodity
            if not (d/'capacity_result.json').exists():continue
            result=json.loads((d/'capacity_result.json').read_text())
            assert result['Checkpoint SHA256']==sha(result['Checkpoint'])
            results.append(result);histories.append(pd.read_csv(d/'epoch_metrics.csv'))
    if not results:return pd.DataFrame(),pd.DataFrame()
    table=pd.DataFrame(results)
    history=pd.concat(histories,ignore_index=True)
    baseline=table[table['Hidden Size'].eq(0)].set_index('Commodity')['Validation MSE']
    table['MSE Gain vs M5 (%)']=100*(1-table['Validation MSE']/table.Commodity.map(baseline))
    atomic_csv(table,root/'all_experiments.csv');atomic_csv(history,root/'all_epoch_metrics.csv')
    names=[f'{split} {m}' for split in ('Train','Validation') for m in METRICS]+['Generalization Gap','Validation / Train MSE','Best Epoch','Parameters','Commodity Parameters','MSE Gain vs M5 (%)']
    rows=[]
    for size,g in table.groupby('Hidden Size'):
        r={'Hidden Size':size,'Model':DISPLAY[size],'Commodities':len(g)}
        for m in names:
            x=pd.to_numeric(g[m],errors='coerce');r[m]=x.mean();r[m+' Commodities']=x.count()
        rows.append(r)
    mean=pd.DataFrame(rows)
    atomic_csv(mean,root/'equal_weight_metrics.csv')
    for metric,filename in [('Validation MSE','validation_mse_by_commodity.csv'),('Generalization Gap','generalization_gap_by_commodity.csv'),('MSE Gain vs M5 (%)','mse_gain_by_commodity.csv'),('Validation / Train MSE','validation_train_ratio_by_commodity.csv')]:
        table.pivot(index='Commodity',columns='Hidden Size',values=metric).to_csv(root/filename)
    return table,history


def charts(root,table,history,commodities):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={0:'#888888',4:'#2b7bba',8:'#26886d',16:'#d17b36',32:'#8256ac'}
    for metric,filename in [('train_mse','train_mse_curves.png'),('validation_mse','validation_mse_curves.png'),('train_mae','train_mae_curves.png'),('validation_mae','validation_mae_curves.png')]:
        fig,axes=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
        for ax,commodity in zip(axes.flat,commodities):
            for size in SIZES:
                g=history[(history.Commodity==commodity)&(history['Hidden Size']==size)].sort_values('epoch')
                if g[metric].notna().any():ax.plot(g.epoch,g[metric],label=DISPLAY[size],color=colors[size],linewidth=1.5)
            ax.set_title(commodity);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5)
        fig.suptitle(metric.replace('_',' ').upper()+(' (reused per-epoch Train MAE unavailable)' if metric=='train_mae' else ''))
        fig.savefig(root/filename,dpi=160);plt.close(fig)
    means=table.groupby('Hidden Size').mean(numeric_only=True).reindex(SIZES)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    for ax,metric,title in zip(axes,['Generalization Gap','Validation / Train MSE','MSE Gain vs M5 (%)'],['Validation MSE − train MSE','Validation MSE / train MSE','MSE gain vs no Commodity (%)']):
        ax.bar(range(len(SIZES)),means[metric],color=[colors[s] for s in SIZES]);ax.set_xticks(range(len(SIZES)),['M5','4','8','16','32']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.axhline(1 if metric=='Validation / Train MSE' else 0,color='#444444',linewidth=.8)
    fig.suptitle('Equal-weight mean across eight commodities | seed 42');fig.savefig(root/'generalization_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for ax,metric,title in [(axes[0],'train_mse','Copper: online train MSE'),(axes[1],'validation_mse','Copper: validation MSE')]:
        for size in SIZES:
            g=history[(history.Commodity=='copper')&(history['Hidden Size']==size)].sort_values('epoch')
            ax.plot(g.epoch,g[metric],label=DISPLAY[size],color=colors[size]);best=table[(table.Commodity=='copper')&(table['Hidden Size']==size)]['Best Epoch'].iloc[0]
            ax.scatter([best],g.loc[g.epoch.eq(best),metric],color=colors[size],s=25)
        ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(root/'copper_loss_curves.png',dpi=160);plt.close(fig)


def run(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
            raise RuntimeError('Mac MPS GPU required; CPU fallback disabled')
        torch.set_num_threads(2)
        base=read_config(CONFIG)
        assert base['training']['seed']==42 and base['training']['device']=='mps'
        labels=prepare(base)
        verify_prior(base,labels)
        identity={'base_config':base,'sizes':list(SIZES),'prior':str(PREVIOUS),'horizon':60,'sample_mode':'common',
            'dataset_manifest_sha256':sha(Path(base['dataset_root'])/'manifest.json'),
            'multi_manifest_sha256':sha(Path(make_config(base,32,root)['multi_horizon_root'])/'manifest.json')}
        path=root/'experiment_identity.json'
        if path.exists():assert json.loads(path.read_text())==identity
        else:atomic_text(path,json.dumps(identity,indent=2))
        for commodity in base['commodities']:
            train,validation=loaders(make_config(base,32,root),commodity)
            for size in SIZES:
                out=root/f'hidden_{size}'/commodity;out.mkdir(parents=True,exist_ok=True)
                if (out/'capacity_result.json').exists():
                    print(f'SKIP {commodity} h={size}',flush=True);continue
                config=make_config(base,size,root);model=BASELINE if size==0 else FULL
                trainer=Trainer(config,commodity,model,out)
                atomic_text(out/'resolved_config.json',json.dumps(config,indent=2))
                reused=size in (0,32)
                if reused:
                    source=PREVIOUS/'horizon_60'/commodity/model
                else:
                    source=out
                    if (out/'last_checkpoint.pt').exists():trainer.resume(out/'last_checkpoint.pt')
                    print(f'TRAIN {commodity} h={size} | {len(train.dataset)} train; {len(validation.dataset)} validation | params={parameter_count(trainer.model)}',flush=True)
                    trainer.fit(train,validation)
                    finish(trainer,validation,out)
                evaluate_run(trainer,train,validation,source,out,size,reused)
                table,history=collect(root,base['commodities'])
                print(f'PROGRESS {len(table)}/40 evaluated',flush=True)
                del trainer;torch.mps.empty_cache()
        table,history=collect(root,base['commodities'])
        assert len(table)==40 and int(table.Reused.sum())==16
        charts(root,table,history,base['commodities'])
        print(pd.read_csv(root/'equal_weight_metrics.csv').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    run(args.output_dir)

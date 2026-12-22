"""Freeze the specified 60-day validation-selected models, then evaluate the 2025 holdout."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
from models.commodity.capacity_experiment import BASELINE, FULL, KEYS
from models.commodity.horizon_ablation import sha
from models.commodity.metrics import evaluate_predictions
from models.commodity.model import create_model, parameter_count
from models.commodity.round1 import BatchedDataset, atomic_csv, atomic_text

PREVIOUS=Path('experiments/commodity_v2/commodity_lookback_three_horizons_seed42')
ROOT=Path('experiments/commodity_v2/final_frozen_test_2025')
SELECTION={'brent':60,'coking_coal':30,'copper':0,'crude_sc':10,'gold':10,'lead':0,'natural_gas':0,'zinc':60}
METRICS=['MAE','MSE','RMSE','Mean RankIC','RankICIR','Industry Pearson','OOS R2']


def freeze_checkpoint(row):
    checkpoint=Path(row['Checkpoint'])
    assert sha(checkpoint)==row['Checkpoint SHA256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=state['config'];commodity=row['Commodity'];lookback=int(row['Commodity Lookback'])
    name=BASELINE if lookback==0 else FULL
    assert state['commodity']==commodity and state['model_name']==name
    assert config['prediction_horizon']==60 and config['sample_mode']=='common'
    assert config['fusion_dropout']==0.1 and config['training']['seed']==42
    assert config['encoders']['stock']['hidden_size']==64 and config['head_hidden_sizes']==[128,64]
    assert config['encoders']['factor']['hidden_sizes']==[64] and config['encoders']['factor']['output_size']==32
    assert config['encoders']['fundamental']['hidden_sizes']==[64] and config['encoders']['fundamental']['output_size']==32
    if lookback:
        assert config['encoders']['commodity']['hidden_size']==8 and config.get('commodity_lookback',60)==lookback
        assert set(config['models'][name])=={'commodity','stock','factor','fundamental'}
    else:assert set(config['models'][name])=={'stock','factor','fundamental'}
    directory=Path(row['Prediction Directory'])
    assert config==json.loads((directory/'resolved_config.json').read_text())
    history=pd.read_csv(checkpoint.parent/'training_log.csv')
    assert state['epoch']==state['best_epoch']==int(row['Best Epoch'])==int(history.loc[history.validation_mae.idxmin(),'epoch'])
    train_path=directory/'train_best_predictions.parquet'
    train=pd.read_parquet(train_path,columns=['commodity','trade_date','ticker','label'])
    assert train.commodity.eq(commodity).all() and train.trade_date.astype(str).str[:4].isin(['2021','2022','2023']).all()
    assert not train.duplicated(KEYS).any() and len(train)==int(row['Train Samples'])
    train_mean=float(train.label.to_numpy(np.float64).mean())
    assert np.isclose(train_mean,row['Training Label Mean'],rtol=1e-12,atol=1e-15)
    return {'commodity':commodity,'model':'M5' if lookback==0 else 'M6','model_name':name,
        'commodity_lookback':lookback if lookback else None,'config':config,'checkpoint':str(checkpoint),
        'checkpoint_sha256':row['Checkpoint SHA256'],'best_epoch':int(row['Best Epoch']),
        'parameters':int(row['Parameters']),'train_label_mean':train_mean,'train_samples':int(row['Train Samples']),
        'train_predictions_path':str(train_path),'train_predictions_sha256':sha(train_path),
        'validation_metrics':{metric:float(row['Validation '+metric]) for metric in METRICS},
        'validation_samples':int(row['Validation Samples']),'validation_prediction_dir':str(directory)}


def freeze(root):
    root.mkdir(parents=True,exist_ok=True)
    path=root/'frozen_model_config.json'
    if path.exists():
        data=json.loads(path.read_text());assert data['specified_lookbacks']==SELECTION
        print('Using existing frozen specification:',path,flush=True);return data
    all_results=pd.read_csv(PREVIOUS/'all_experiments.csv')
    chosen=pd.read_csv(PREVIOUS/'candidate_best_by_commodity.csv')
    chosen=chosen[chosen.Horizon.eq(60)].set_index('Commodity')
    assert len(chosen)==8 and chosen['Commodity Lookback'].to_dict()==SELECTION
    all_results=all_results[all_results.Horizon.eq(60)].set_index(['Commodity','Commodity Lookback'])
    models=[]
    for commodity,lookback in SELECTION.items():
        final=freeze_checkpoint(all_results.loc[(commodity,lookback),:].to_dict() | {'Commodity':commodity,'Commodity Lookback':lookback})
        baseline=None
        if lookback:
            baseline=freeze_checkpoint(all_results.loc[(commodity,0),:].to_dict() | {'Commodity':commodity,'Commodity Lookback':0})
            assert final['train_label_mean']==baseline['train_label_mean'] and final['train_samples']==baseline['train_samples']
        models.append({'commodity':commodity,'final':final,'baseline':baseline})
    config=models[0]['final']['config'];dataset=Path(config['dataset_root']);multi=Path(config['multi_horizon_root'])
    prior_identity=json.loads((PREVIOUS/'experiment_identity.json').read_text())
    dataset_hash=sha(dataset/'manifest.json');multi_hash=sha(multi/'manifest.json')
    assert dataset_hash==prior_identity['dataset_manifest_sha256'] and multi_hash==prior_identity['multi_manifest_sha256']
    multi_manifest=json.loads((multi/'manifest.json').read_text());manifest=json.loads((dataset/'manifest.json').read_text())
    previous_horizon=json.loads(Path('experiments/commodity_v2/horizon_ablation_common_seed42/experiment_identity.json').read_text())
    # Record pre-existing hashes without opening either the test-label Parquet or test input arrays.
    expected=dict(multi_manifest['frozen_input_sha256'])|previous_horizon['multi_dataset_hashes']
    assert expected[str(dataset/'manifest.json')]==dataset_hash and expected[str(multi/'manifest.json')]==multi_hash
    assert all(m['final']['config']['dataset_root']==str(dataset) and m['final']['config']['multi_horizon_root']==str(multi) for m in models)
    data={'frozen_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'prediction_horizon':60,'sample_mode':'common','seed':42,
          'fusion_dropout':0.1,'commodity_hidden_size':8,'stock_hidden_size':64,'specified_lookbacks':SELECTION,
          'selection_source':str(PREVIOUS/'candidate_best_by_commodity.csv'),'selection_source_sha256':sha(PREVIOUS/'candidate_best_by_commodity.csv'),
          'data_version':manifest['version'],'multi_horizon_version':multi_manifest['version'],'dataset_root':str(dataset),'multi_horizon_root':str(multi),
          'split_bounds':manifest['split_bounds'],'expected_dataset_sha256':expected,
          'model_source_sha256':{str(p):sha(p) for p in [Path('models/commodity/model.py'),Path('models/commodity/metrics.py'),Path('data/commodity/fundamental_v2_dataset.py'),Path(__file__)]},
          'selection_rule':'Fixed user-specified validation-selected configurations; no test-dependent adaptation.',
          'models':models}
    atomic_text(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    table=[]
    for entry in models:
        m=entry['final'];b=entry['baseline']
        table.append({'Commodity':entry['commodity'],'Model':m['model'],'Commodity Lookback':m['commodity_lookback'],
            'Prediction Horizon':60,'Fusion Dropout':0.1,'Seed':42,'Sample Mode':'common','Best Epoch':m['best_epoch'],
            'Parameters':m['parameters'],'Training Label Mean':m['train_label_mean'],'Checkpoint':m['checkpoint'],'Checkpoint SHA256':m['checkpoint_sha256'],
            'M5 Baseline Checkpoint':b['checkpoint'] if b else None,'M5 Baseline SHA256':b['checkpoint_sha256'] if b else None})
    atomic_csv(pd.DataFrame(table),root/'table1_frozen_models.csv')
    print(f'FROZEN before test access: {path} | SHA256 {sha(path)} | 8 selected + 5 M5 comparators',flush=True)
    return data


def verify_frozen(data):
    assert all(sha(Path(p))==digest for p,digest in data['expected_dataset_sha256'].items())
    assert all(sha(Path(p))==digest for p,digest in data['model_source_sha256'].items())
    for entry in data['models']:
        for spec in (entry['final'],entry['baseline']):
            if spec:
                assert sha(Path(spec['checkpoint']))==spec['checkpoint_sha256']
                assert sha(Path(spec['train_predictions_path']))==spec['train_predictions_sha256']


def predict(spec,loader):
    config=spec['config'];state=torch.load(spec['checkpoint'],map_location='cpu',weights_only=True)
    assert state['config']==config and state['epoch']==spec['best_epoch'] and state['commodity']==spec['commodity']
    model=create_model(config,spec['model_name']);model.load_state_dict(state['model_state_dict'],strict=True)
    assert parameter_count(model)==spec['parameters']
    device=torch.device(config['training']['device']);model.to(device).eval()
    rows=[]
    with torch.inference_mode():
        for batch in loader:
            inputs={k:batch[k].to(device) for k in model.fields}
            predicted=model(inputs).cpu().reshape(-1);target=batch['target_return'].reshape(-1)
            assert predicted.shape==target.shape and torch.isfinite(predicted).all() and torch.isfinite(target).all()
            rows.extend(zip(batch['commodity'],batch['trade_date'],batch['ticker'],predicted.tolist(),target.tolist()))
    pred=pd.DataFrame(rows,columns=KEYS+['prediction','label'])
    expected=loader.dataset.source.samples_frame.copy();expected.trade_date=expected.trade_date.map(str)
    pd.testing.assert_frame_equal(pred[KEYS].reset_index(drop=True),expected[KEYS].reset_index(drop=True),check_dtype=False)
    np.testing.assert_array_equal(pred.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
    pred['target_end_date']=expected.target_end_date.map(str)
    pred['model']=spec['model'];pred['commodity_lookback']=spec['commodity_lookback'];pred['checkpoint_sha256']=spec['checkpoint_sha256']
    pred['training_label_mean']=spec['train_label_mean'];pred['prediction_horizon']=60
    y=pred.label.to_numpy(np.float64);p=pred.prediction.to_numpy(np.float64);err=p-y
    mse=float(np.mean(err**2));baseline_mse=float(np.mean((y-spec['train_label_mean'])**2));assert baseline_mse>0
    rank=evaluate_predictions(pred,**config['metrics']);daily=pred.groupby('trade_date')[['prediction','label']].mean()
    pearson=daily.prediction.corr(daily.label)
    metrics={'Commodity':spec['commodity'],'Model':spec['model'],'Commodity Lookback':spec['commodity_lookback'],
        'MAE':float(np.mean(np.abs(err))),'MSE':mse,'RMSE':float(np.sqrt(mse)),'Mean RankIC':rank['mean_rank_ic'],
        'RankICIR':rank['rank_ic_ir'],'Industry Pearson':float(pearson) if pd.notna(pearson) else None,'OOS R2':1-mse/baseline_mse,
        'Historical Mean Test MSE':baseline_mse,'Training Label Mean':spec['train_label_mean'],'Samples':len(pred),
        'Prediction Dates':rank['total_dates'],'Valid RankIC Dates':rank['valid_dates'],'Industry Dates':len(daily),
        'First Prediction Date':pred.trade_date.min(),'Last Prediction Date':pred.trade_date.max(),'Last Label End Date':pred.target_end_date.max(),
        'Best Epoch':spec['best_epoch'],'Checkpoint':spec['checkpoint'],'Checkpoint SHA256':spec['checkpoint_sha256']}
    return pred,metrics


def evaluate(root):
    frozen_path=root/'frozen_model_config.json'
    if not frozen_path.is_file():raise RuntimeError('Freeze must be written before test access')
    frozen_hash=sha(frozen_path);data=json.loads(frozen_path.read_text());assert data['specified_lookbacks']==SELECTION
    verify_frozen(data)
    if not torch.backends.mps.is_available():raise RuntimeError('Mac MPS GPU is required by frozen experiment device')
    torch.set_num_threads(2)
    calendar=pd.read_parquet('data/normalized/pilot_2019_2025/trading_calendar.parquet')
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,'trade_date']).sort_values().unique())
    selected_pred=[];baseline_pred=[];selected_rows=[];baseline_rows=[];changes=[];gains=[]
    for entry in data['models']:
        c=entry['commodity'];spec=entry['final'];cfg=spec['config']
        source=FundamentalV2Dataset(root=cfg['dataset_root'],commodity=c,split='test',prediction_horizon=60,
            sample_mode='common',multi_horizon_root=cfg['multi_horizon_root'])
        assert source.samples_frame.split.eq('test').all() and source.samples_frame.common.all()
        dates=pd.to_datetime(source.samples_frame.trade_date);ends=pd.to_datetime(source.samples_frame.target_end_date)
        assert dates.between('2025-01-01','2025-12-31').all() and ends.between('2025-01-01','2025-12-31').all()
        assert (sessions.get_indexer(ends)-sessions.get_indexer(dates)==60).all()
        fast=BatchedDataset(source);fast.verify()
        loader=DataLoader(fast,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=fast.collate,num_workers=0,drop_last=False)
        pred,metrics=predict(spec,loader);selected_pred.append(pred);selected_rows.append(metrics)
        change={'Commodity':c,'Model':spec['model'],'Commodity Lookback':spec['commodity_lookback'],'Validation Samples':spec['validation_samples'],'Test Samples':metrics['Samples']}
        for m in METRICS:
            val=spec['validation_metrics'][m];test=metrics[m];change[f'Validation {m}']=val;change[f'Test {m}']=test;change[f'{m} Change']=test-val if test is not None else None
        changes.append(change)
        b=entry['baseline']
        if b:
            baseline,base_metrics=predict(b,loader)
            pd.testing.assert_frame_equal(pred[KEYS+['label','target_end_date']],baseline[KEYS+['label','target_end_date']],check_exact=True)
            assert metrics['Training Label Mean']==base_metrics['Training Label Mean'] and metrics['Historical Mean Test MSE']==base_metrics['Historical Mean Test MSE']
            baseline_pred.append(baseline);baseline_rows.append(base_metrics)
            gain=100*(base_metrics['MSE']-metrics['MSE'])/base_metrics['MSE']
            rank_change=metrics['Mean RankIC']-base_metrics['Mean RankIC'] if metrics['Mean RankIC'] is not None and base_metrics['Mean RankIC'] is not None else None
        else:base_metrics=metrics;gain=0.0;rank_change=0.0
        gains.append({'Commodity':c,'Final Model':spec['model'],'Commodity Lookback':spec['commodity_lookback'],
            'M5 Test MSE':base_metrics['MSE'],'Selected Test MSE':metrics['MSE'],'MSE Gain (%)':gain,
            'M5 Test Mean RankIC':base_metrics['Mean RankIC'],'Selected Test Mean RankIC':metrics['Mean RankIC'],'RankIC Change':rank_change,
            'M5 Test OOS R2':base_metrics['OOS R2'],'Selected Test OOS R2':metrics['OOS R2'],'Separate M5 Comparator':bool(b)})
        print(f'TEST {c}: {spec["model"]} lookback={spec["commodity_lookback"]} N={metrics["Samples"]} MSE={metrics["MSE"]:.6f} R2={metrics["OOS R2"]:.6f}',flush=True)
        torch.mps.empty_cache()
    selected=pd.DataFrame(selected_rows);baselines=pd.DataFrame(baseline_rows);gain_frame=pd.DataFrame(gains)
    selected_all=pd.concat(selected_pred,ignore_index=True);baseline_all=pd.concat(baseline_pred,ignore_index=True)
    assert len(selected)==8 and len(baselines)==5 and not selected_all.duplicated(KEYS).any() and not baseline_all.duplicated(KEYS).any()
    # Independently check that the selected predictions cover every 60-day common test key exactly once.
    expected=pd.read_parquet(Path(data['multi_horizon_root'])/'labels.parquet',filters=[('split','=','test'),('common','=',True),('prediction_horizon','=',60)])
    expected.trade_date=expected.trade_date.map(str)
    left=selected_all.sort_values(KEYS).reset_index(drop=True);right=expected.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[KEYS],right[KEYS],check_dtype=False)
    np.testing.assert_array_equal(left.label.to_numpy(np.float32),right.target_return.to_numpy(np.float32))
    verify_frozen(data);assert sha(frozen_path)==frozen_hash
    atomic_csv(selected,root/'table2_test_metrics.csv');atomic_csv(pd.DataFrame(changes),root/'table3_validation_test_comparison.csv')
    atomic_csv(gain_frame,root/'table4_commodity_gain.csv');atomic_csv(baselines,root/'m5_baseline_test_metrics.csv')
    selected_all.to_parquet(root/'final_test_predictions.parquet',index=False);atomic_csv(selected_all,root/'final_test_predictions.csv')
    baseline_all.to_parquet(root/'m5_baseline_test_predictions.parquet',index=False);atomic_csv(baseline_all,root/'m5_baseline_test_predictions.csv')
    row={'Commodities':8,'Selected Test Samples':len(selected_all),'Positive OOS R2 Commodities':int(selected['OOS R2'].gt(0).sum()),
        'Positive RankIC Commodities':int(selected['Mean RankIC'].gt(0).sum()),'Commodity Models':5,
        'Positive Commodity MSE Gain Commodities':int(gain_frame['MSE Gain (%)'].gt(0).sum()),
        'Positive Commodity RankIC Change Commodities':int(gain_frame['RankIC Change'].gt(0).sum()),
        'Mean Commodity MSE Gain (all 8) (%)':float(gain_frame['MSE Gain (%)'].mean()),
        'Mean Commodity MSE Gain (5 M6) (%)':float(gain_frame.loc[gain_frame['Separate M5 Comparator'],'MSE Gain (%)'].mean()),
        'Mean Commodity RankIC Change (all 8)':float(gain_frame['RankIC Change'].mean())}
    for metric in METRICS:
        row[metric]=float(selected[metric].mean());row[metric+' Commodities']=int(selected[metric].count())
    atomic_csv(pd.DataFrame([row]),root/'table5_equal_weight_test.csv')
    atomic_text(root/'evaluation_audit.json',json.dumps({'passed':True,'frozen_config_sha256':frozen_hash,
        'frozen_artifacts_unchanged':True,'n_final_models':8,'n_m5_comparators':5,'n_test_samples':len(selected_all),
        'n_m5_baseline_predictions':len(baseline_all),'all_test_keys_exact':True,'label_boundary_violations':0,
        'training_performed':False,'test_dependent_model_selection':False},indent=2))
    print(pd.DataFrame([row]).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT)
    parser.add_argument('stage',choices=['freeze','evaluate']);args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='freeze':freeze(args.output_dir)
        else:evaluate(args.output_dir)


if __name__=='__main__':main()

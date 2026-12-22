"""Twenty-session, PIT-aligned M4 factor sequences and frozen stock ranking keys."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.commodity.exposure_factors import OUTPUT as SOURCE, MARKET_FACTORS, CALENDAR, align_market, hash_file
from data.commodity.exposure_neural_dataset import load_panel, market_sessions, KEYS, TARGET, SPLIT_COUNTS
from data.commodity.exposure_lightgbm_rounds import OUTPUT as ROUNDS
from data.commodity.exposure_commodity_only_ablation import OUTPUT as M4_ROOT
from models.commodity.exposure_neural_experiment import OUTPUT as NEURAL
from models.commodity.exposure_neural_frozen_2025 import OUTPUT as FROZEN
from data.commodity.preprocessing import TrainOnlyScaler

OUTPUT = Path('data/commodity/exposure_commodity_sequence_v1')
WINDOW = 20
COLUMNS = list(MARKET_FACTORS)
GROUP_KEYS = ['group','prediction_date']
SECONDARY = {'M10':'M1_score','M11':'M8_raw_score','M12':'M9_raw_score'}
META = KEYS+['label_end_date','forward_return_60',TARGET,'safe_split','group']


def aligned_snapshots(native, sessions):
    """Use the exact M4 prior-release as-of rule separately on each real commodity."""
    pieces=[]
    for commodity, group in native.groupby('commodity_id',sort=True):
        aligned=align_market(group,sessions).reset_index().assign(commodity_id=commodity)
        valid=aligned.commodity_source_date.notna()
        assert aligned.loc[valid,'commodity_source_date'].lt(aligned.loc[valid,'prediction_date']).all()
        assert aligned.loc[valid,'state_known_date'].lt(aligned.loc[valid,'prediction_date']).all()
        assert np.isfinite(aligned.loc[:,COLUMNS].to_numpy(float)).any()
        assert not np.isinf(aligned[COLUMNS].to_numpy(float)).any()
        pieces.append(aligned)
    result=pd.concat(pieces,ignore_index=True)
    assert result.commodity_id.nunique()==8 and not result.duplicated(['commodity_id','prediction_date']).any()
    return result.sort_values(['commodity_id','prediction_date']).reset_index(drop=True)


def group_snapshots(aligned, groups):
    """Equally aggregate valid linked commodities at every market date, independently of stocks."""
    pieces=[]
    for group in sorted(groups):
        members=group.split('|')
        selected=aligned[aligned.commodity_id.isin(members)].sort_values(['prediction_date','commodity_id'])
        grouped=selected.groupby('prediction_date',sort=True)
        assert grouped.size().eq(len(members)).all()
        values=grouped[COLUMNS].mean()
        counts=grouped[COLUMNS].count().rename(columns=lambda f:f'valid_count_{f}')
        pieces.append(values.join(counts).reset_index().assign(group=group))
    return pd.concat(pieces,ignore_index=True).sort_values(GROUP_KEYS).reset_index(drop=True)


def make_sequences(panel, snapshots, sessions):
    """Materialize one window per fixed combination/prediction date and preserve stock labels."""
    assert panel.groupby('stock_id').group.nunique().eq(1).all()
    assert panel.groupby(GROUP_KEYS).safe_split.nunique().eq(1).all()
    g=panel.groupby(GROUP_KEYS,sort=True)
    group_index=g.agg(safe_split=('safe_split','first'),label_end_date=('label_end_date','first'),
                       stock_count=(TARGET,'size'),target_mean=(TARGET,'mean'),
                       target_square_mean=(TARGET,lambda x:np.mean(x.to_numpy(float)**2))).reset_index()
    assert g.label_end_date.nunique().eq(1).all()
    group_index['within_label_variance']=(group_index.target_square_mean-group_index.target_mean**2).clip(lower=0)
    group_index['sequence_index']=np.arange(len(group_index))
    values=np.empty((len(group_index),WINDOW,len(COLUMNS)),float)
    dates=np.empty((len(group_index),WINDOW),dtype='datetime64[ns]')
    fit_keys=[]
    for name,groups in group_index.groupby('group',sort=True):
        daily=snapshots[snapshots.group.eq(name)].set_index('prediction_date').reindex(sessions)
        ends=sessions.get_indexer(groups.prediction_date)
        assert (ends>=WINDOW-1).all()
        positions=ends[:,None]+np.arange(-WINDOW+1,1)
        values[groups.sequence_index]=daily[COLUMNS].to_numpy(float)[positions]
        dates[groups.sequence_index]=sessions.to_numpy(dtype='datetime64[ns]')[positions]
        train=groups.safe_split.eq('train').to_numpy()
        used=np.unique(positions[train].ravel())
        fit_keys.append(daily.iloc[used][COLUMNS].rename_axis('trade_date').reset_index().assign(group=name))
    assert np.array_equal(dates[:,-1],group_index.prediction_date.to_numpy(dtype='datetime64[ns]'))
    assert (np.diff(dates,axis=1)>np.timedelta64(0,'D')).all()
    assert ((sessions.get_indexer(group_index.label_end_date)-sessions.get_indexer(group_index.prediction_date))==60).all()
    stock=panel.merge(group_index[GROUP_KEYS+['sequence_index']],on=GROUP_KEYS,validate='many_to_one')
    # This is an exact float64 comparison to the five original raw M4 model inputs.
    original=stock[COLUMNS].to_numpy(float)
    endpoint=values[stock.sequence_index.to_numpy(),-1]
    np.testing.assert_array_equal(endpoint,original)
    train_obs=pd.concat(fit_keys,ignore_index=True)
    assert not train_obs.duplicated(['group','trade_date']).any() and train_obs.trade_date.max()<=pd.Timestamp('2023-12-31')
    scaler=TrainOnlyScaler.fit(train_obs,COLUMNS,train_obs.trade_date.min(),'2023-12-31')
    scaled,mask=scaler.transform(values)
    assert not np.isinf(values).any() and np.isfinite(scaled).all()
    return group_index, stock, values, dates, scaled, mask, scaler, train_obs


def frozen_secondary(panel):
    """Use the previously frozen per-stock predictions; M1 training scores are inferred from its 200-tree booster."""
    config=json.loads((ROUNDS/'experiment_config.json').read_text())
    m1=next(x for x in config['model_files'] if x['model']=='M1')
    assert m1['num_trees']==200 and hash_file(ROUNDS/m1['model_path'])==m1['model_sha256']
    previous=json.loads((FROZEN/'frozen_config.json').read_text())
    files=[ROUNDS/m1['model_path']]
    for model,epoch in [('M8',1),('M9',11)]:
        spec=previous['models'][model]
        path=Path(spec['path'])
        assert spec['epoch']==epoch and hash_file(path)==spec['sha256']
        assert hash_file(path)==hash_file(NEURAL/model/f'epoch_{epoch:03d}.pt')
        files.append(path)
    before={str(p):hash_file(p) for p in files}
    meta=KEYS+['label_end_date','forward_return_60',TARGET,'commodity_count']
    with TemporaryDirectory(prefix='commodity_m1_frozen_') as temp:
        root=Path(temp)
        config=config|{'model_files':[m1]}
        panel[meta+config['feature_sets']['M1']].to_parquet(root/'panel.parquet',index=False)
        (root/'config.json').write_text(json.dumps(config))
        subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_test_worker',
                        str(root/'panel.parquet'),str(root/'config.json'),str(ROUNDS),str(root/'pred.parquet')],check=True)
        prediction=pd.read_parquet(root/'pred.parquet')
    pd.testing.assert_frame_equal(panel[meta],prediction[meta],check_dtype=False,check_exact=True)
    score=panel[META].copy().assign(M1_score=prediction.M1_score)
    prior=pd.read_csv(FROZEN/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    for model,epoch in [('M8',1),('M9',11)]:
        saved=pd.read_csv(NEURAL/model/'best_hierarchical_rankic_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
        assert saved.epoch.eq(epoch).all()
        val_test=prior[KEYS+['label_end_date','forward_return_60',TARGET,'group',f'{model}_raw_score']].copy()
        val_test['safe_split']=np.where(val_test.prediction_date.dt.year.eq(2024),'validation','test')
        old_val=saved[saved.safe_split.eq('validation')].rename(columns={'raw_score':f'{model}_raw_score'})
        compare=val_test[val_test.safe_split.eq('validation')]
        pd.testing.assert_frame_equal(old_val[compare.columns].sort_values(KEYS).reset_index(drop=True),
                                      compare.sort_values(KEYS).reset_index(drop=True),check_dtype=False,check_exact=True)
        train=saved[saved.safe_split.eq('train')].rename(columns={'raw_score':f'{model}_raw_score'})
        joined=pd.concat([train[META+[f'{model}_raw_score']],val_test[META+[f'{model}_raw_score']]],ignore_index=True)
        expected=score[META].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,joined[META].sort_values(KEYS).reset_index(drop=True),check_dtype=False,check_exact=True)
        score=score.merge(joined[KEYS+[f'{model}_raw_score']],on=KEYS,validate='one_to_one')
    ref=score[score.safe_split.ne('train')].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(ref[KEYS+list(SECONDARY.values())],prior[KEYS+list(SECONDARY.values())].sort_values(KEYS).reset_index(drop=True),
                                  check_dtype=False,check_exact=True)
    assert np.isfinite(score[list(SECONDARY.values())]).all().all()
    assert before=={str(p):hash_file(p) for p in files}
    return score[KEYS+list(SECONDARY.values())],before


def build(out=OUTPUT):
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    inputs=[SOURCE/'commodity_native_states.parquet',SOURCE/'stock_factors.parquet',SOURCE/'stock_commodity_factors.parquet',
            CALENDAR,M4_ROOT/'experiment_config.json',ROUNDS/'experiment_config.json',FROZEN/'frozen_config.json',
            FROZEN/'sample_predictions.csv',*(NEURAL/m/'best_hierarchical_rankic_predictions.csv' for m in ('M8','M9'))]
    before={str(p):hash_file(p) for p in inputs}
    m4=json.loads((M4_ROOT/'experiment_config.json').read_text())
    assert m4['feature_sets']['M4']==COLUMNS
    panel=load_panel()
    assert panel.safe_split.value_counts().to_dict()==SPLIT_COUNTS
    assert panel.group.nunique()==11
    native=pd.read_parquet(SOURCE/'commodity_native_states.parquet')
    sessions=market_sessions()
    aligned=aligned_snapshots(native,sessions)
    snapshots=group_snapshots(aligned,panel.group.unique())
    group,stock,raw,dates,scaled,mask,scaler,train_obs=make_sequences(panel,snapshots,sessions)
    frozen,weights=frozen_secondary(panel)
    stock=stock[META+['sequence_index','stock_active','commodity_count',*COLUMNS]].merge(frozen,on=KEYS,validate='one_to_one')
    assert len(stock)==49442 and stock.stock_id.nunique()==49
    assert stock.safe_split.value_counts().to_dict()==SPLIT_COUNTS
    counts={str(k):int(v) for k,v in group.safe_split.value_counts().items()}
    missing={}
    for split,g in group.groupby('safe_split'):
        m=mask[g.sequence_index]
        missing[split]={'sequences':len(g),'sequences_with_missing':int((~m).any(axis=(1,2)).sum()),
                        'missing_cells':int((~m).sum()),'total_cells':int(m.size),
                        'fully_missing_steps':int((~m.any(axis=2)).sum()),'empty_windows':int((~m.any(axis=(1,2))).sum()),
                        'missing_by_factor':dict(zip(COLUMNS,(~m).sum(axis=(0,1)).astype(int).tolist()))}
    preprocessing={'columns':scaler.columns,'mean':scaler.mean.tolist(),'scale':scaler.scale.tolist(),'train_end':scaler.train_end}
    manifest={'version':'commodity_state_sequence_v1','features':COLUMNS,'sequence_length':WINDOW,'input_shape':[WINDOW,5],
              'stock_samples':SPLIT_COUNTS,'group_date_samples':counts,'groups':11,'stocks':49,'commodities':8,
              'preprocessing':preprocessing,'scaler_fit_rows':len(train_obs),'scaler_fit_first_date':str(train_obs.trade_date.min().date()),
              'scaler_fit_last_date':str(train_obs.trade_date.max().date()),'scaler_population':'distinct group/date snapshots used in train windows',
              'missing':missing,'endpoint_exact':True,'endpoint_stock_field_checks':len(stock)*len(COLUMNS),
              'pit_policy':'strictly earlier native source and state-known dates; fixed group membership; no backward filling',
              'group_training_objective':'stock-count-weighted group mean squared error plus fixed within-group label variance',
              'frozen_individual_weights':weights,'source_sha256':before}
    assert before=={str(p):hash_file(p) for p in inputs}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.commodity_sequence_',dir=out.parent) as temp:
        stage=Path(temp)/'data';stage.mkdir()
        aligned.to_parquet(stage/'aligned_market_snapshots.parquet',index=False)
        snapshots.to_parquet(stage/'group_snapshots.parquet',index=False)
        group.to_parquet(stage/'group_index.parquet',index=False)
        stock.to_parquet(stage/'stock_index.parquet',index=False)
        np.savez_compressed(stage/'sequences.npz',raw=raw,dates=dates,values=scaled,mask=mask)
        manifest['artifacts']={p.name:hash_file(p) for p in stage.iterdir()}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        stage.rename(out)
    print(json.dumps({k:manifest[k] for k in ('stock_samples','group_date_samples','missing','endpoint_stock_field_checks','scaler_fit_rows','scaler_fit_last_date')},ensure_ascii=False,indent=2))
    return out


class CommoditySequenceData:
    def __init__(self,root=OUTPUT,include_test=True):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        assert self.manifest['features']==COLUMNS and self.manifest['sequence_length']==WINDOW
        for name,digest in self.manifest['artifacts'].items():
            assert hash_file(self.root/name)==digest
        filters=None if include_test else [('safe_split','in',['train','validation'])]
        self.groups=pd.read_parquet(self.root/'group_index.parquet',filters=filters)
        self.stock=pd.read_parquet(self.root/'stock_index.parquet',filters=filters)
        with np.load(self.root/'sequences.npz') as arrays:
            self.values=arrays['values']
            self.raw=arrays['raw']
            self.mask=arrays['mask']
            self.dates=arrays['dates']
        assert np.isfinite(self.values).all()
        assert np.array_equal(self.mask,np.isfinite(self.raw))
        assert self.values.shape[1:]==(WINDOW,len(COLUMNS))
        for path,digest in self.manifest['frozen_individual_weights'].items():
            assert hash_file(Path(path))==digest

    def dataset(self,split):
        return CommoditySequenceDataset(self,split)


class CommoditySequenceDataset(Dataset):
    """Only group/date rows are physically sampled; stock counts preserve objective weighting."""
    def __init__(self,data,split):
        if split not in set(data.groups.safe_split):
            raise ValueError(f'Split not loaded: {split}')
        self.data,self.split=data,split
        self.samples_frame=data.groups[data.groups.safe_split.eq(split)].reset_index(drop=True)
        self.stock_frame=data.stock[data.stock.safe_split.eq(split)].reset_index(drop=True)
        self.indices=self.samples_frame.sequence_index.to_numpy()
        self.targets=self.samples_frame.target_mean.to_numpy(np.float32)
        self.weights=self.samples_frame.stock_count.to_numpy(np.float32)
        self.variance=self.samples_frame.within_label_variance.to_numpy(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,index):
        source=self.indices[index]
        return {'commodity_x':torch.from_numpy(self.data.values[source].copy()),
                'commodity_mask':torch.from_numpy(self.data.mask[source].copy()),
                'target':torch.tensor(self.targets[index]),'weight':torch.tensor(self.weights[index]),
                'within_variance':torch.tensor(self.variance[index]),'sample_index':int(index)}


if __name__=='__main__':
    build()

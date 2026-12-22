"""One shared Commodity LSTM, fixed 100-epoch training and 2024-only selection."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from data.commodity.exposure_commodity_sequence import CommoditySequenceData, SECONDARY, TARGET, KEYS, hash_file
from models.commodity.exposure_commodity_lstm_trainer import CommodityLSTMTrainer, DEFAULT_CONFIG, make_loader, selection_metrics, PRIMARY
from models.commodity.model import parameter_count

OUTPUT=Path('experiments/commodity_v2/exposure_commodity_lstm_seed42')
MAIN='mean_hierarchical_rankic'


def select_epochs(history):
    h=history.sort_values('epoch').copy()
    h[MAIN]=h[[f'{m}_Mean_RankIC' for m in SECONDARY]].mean(axis=1,skipna=False)
    fields={ 'best_hierarchical_rankic':(MAIN,'max'),
             'best_commodity_rankic':('Commodity_Mean_RankIC','max'),
             'best_mse':('Validation_MSE','min')}
    result={}
    for name,(field,direction) in fields.items():
        if not np.isfinite(h[field]).all():
            raise ValueError(f'Invalid selection metric {field}')
        best=h[field].idxmax() if direction=='max' else h[field].idxmin()
        result[name]=int(h.loc[best,'epoch'])
    result['last']=int(h.epoch.max())
    return h,result


def run(out=OUTPUT,device='mps'):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    cfg=yaml.safe_load(DEFAULT_CONFIG.read_text())['training'] | {'device':device}
    assert cfg['max_epochs']==100 and cfg['seed']==42
    data=CommoditySequenceData(include_test=False)
    assert data.stock.safe_split.value_counts().to_dict()=={'train':31720,'validation':8871}
    assert data.groups.safe_split.value_counts().to_dict()=={'train':7311,'validation':1999}
    assert not data.stock.duplicated(KEYS).any()
    assert set(data.groups.safe_split)=={'train','validation'}
    assert data.stock.label_end_date.le(pd.Timestamp('2024-12-31')).all()
    train=data.stock[data.stock.safe_split.eq('train')]
    val=data.stock[data.stock.safe_split.eq('validation')]
    assert train.label_end_date.max()<val.prediction_date.min()
    assert data.manifest['scaler_fit_last_date']<'2024-01-01'
    weights=data.stock.groupby('sequence_index')[TARGET].agg(['size','mean'])
    grouped=data.groups.set_index('sequence_index')
    assert weights['size'].equals(grouped.stock_count.reindex(weights.index))
    np.testing.assert_allclose(weights['mean'],grouped.target_mean.reindex(weights.index),atol=1e-14)
    hashes=data.manifest['source_sha256']|data.manifest['frozen_individual_weights']
    hashes.update({str(data.root/name):digest for name,digest in data.manifest['artifacts'].items()})
    hashes[str(data.root/'manifest.json')]=hash_file(data.root/'manifest.json')
    assert hashes=={p:hash_file(Path(p)) for p in hashes}
    manifest={'training':cfg,'dataset_manifest_sha256':hash_file(data.root/'manifest.json'),
              'stock_samples':data.stock.safe_split.value_counts().to_dict(),
              'group_date_samples':data.groups.safe_split.value_counts().to_dict(),
              'primary_selection':MAIN,'selection_ties':'earliest epoch',
              'secondary_models':SECONDARY,'test_labels_loaded':False,
              'source_sha256':hashes,'preprocessing':data.manifest['preprocessing']}
    path=out/'experiment_config.json'
    if path.exists():
        assert json.loads(path.read_text())==manifest
    else:
        path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    trainer=CommodityLSTMTrainer(data,out,cfg)
    prior=sorted(out.glob('epoch_[0-9][0-9][0-9].pt'))
    if prior:
        trainer.load_checkpoint(int(prior[-1].stem.split('_')[-1]))
    print(f'Device={trainer.device}, params={parameter_count(trainer.model)}, start epoch={trainer.completed_epoch+1}',flush=True)
    trainer.fit()
    history,chosen=select_epochs(pd.DataFrame(trainer.history))
    assert history.epoch.tolist()==list(range(1,101))
    assert np.isfinite(history.select_dtypes('number')).all().all()
    history.to_csv(out/'history.csv',index=False)
    train_loader=make_loader(data,'train',cfg,evaluation=True)
    val_loader=make_loader(data,'validation',cfg,evaluation=True)
    rows=[]
    for label,epoch in chosen.items():
        source=trainer.checkpoint_path(epoch)
        alias=out/f'{label}.pt'
        if alias.exists():
            assert hash_file(alias)==hash_file(source)
        else:
            shutil.copy2(source,alias)
        trainer.load_checkpoint(epoch)
        # Verify checkpoint reload reproduces the recorded validation metrics and stock-weighted MSE.
        train_pred=trainer.predict(train_loader)
        val_pred=trainer.predict(val_loader)
        expected=history.loc[history.epoch.eq(epoch)].iloc[0]
        actual=selection_metrics(val_pred)
        for field,value in actual.items():
            np.testing.assert_allclose(value,expected[field],atol=1e-10,rtol=1e-9)
        for pred,field in ((train_pred,'Train_MSE'),(val_pred,'Validation_MSE')):
            np.testing.assert_allclose(np.mean((pred[PRIMARY]-pred[TARGET])**2),expected[field],atol=1e-10,rtol=1e-9)
        cols=KEYS+['label_end_date','safe_split','group',TARGET,'forward_return_60','sequence_index',PRIMARY,*SECONDARY.values(),*[f'{m}_score' for m in SECONDARY]]
        pd.concat([train_pred[cols],val_pred[cols]],ignore_index=True).assign(epoch=epoch).to_csv(out/f'{label}_predictions.csv',index=False)
        rows.append({'selection':label,'checkpoint':alias.name,'sha256':hash_file(alias),**expected.to_dict()})
    pd.DataFrame(rows).to_csv(out/'selected_checkpoints.csv',index=False)
    assert hashes=={p:hash_file(Path(p)) for p in hashes}
    (out/'training_audit.json').write_text(json.dumps({'passed':True,'device':str(trainer.device),'epochs':100,
        'parameter_count':parameter_count(trainer.model),'test_labels_loaded':False,'scope':'2021-2024',
        'stock_samples':manifest['stock_samples'],'group_date_samples':manifest['group_date_samples'],
        'source_hashes_unchanged':True,'weights_and_samples_verified':True,
        'checkpoint_metrics_reproduced':True,'selection':chosen},indent=2)+'\n')
    print('Completed:',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    run(a.output,a.device)

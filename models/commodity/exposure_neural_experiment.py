"""Train M8/M9 for 100 epochs, validating on 2024 only."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
import yaml

from data.commodity.exposure_neural_dataset import ExposureNeuralData, M4_ROOT, HIERARCHICAL, STOCK_FEATURES, TARGET, hash_file
from models.commodity.exposure_neural_trainer import NeuralRankTrainer, DEFAULT_CONFIG, make_loader, rank_metrics

OUTPUT = Path('experiments/commodity_v2/exposure_neural_rank_seed42')
SELECTIONS = {'best_hierarchical_rankic':('hierarchical_Mean_RankIC','max'),
              'best_raw_rankic':('raw_Mean_RankIC','max'),
              'best_mse':('Validation_MSE','min')}


def selected_epochs(history):
    history = history.sort_values('epoch')
    selected = {}
    for name,(field,direction) in SELECTIONS.items():
        values = history[field]
        if not values.notna().any():
            raise ValueError(f'No valid value for {field}')
        index = values.idxmax() if direction=='max' else values.idxmin()
        selected[name] = int(history.loc[index,'epoch'])
    selected['last'] = int(history.epoch.max())
    return selected


def export_checkpoints(trainer, loaders):
    history = pd.DataFrame(trainer.history)
    assert history.epoch.tolist()==list(range(1,101))
    selections = selected_epochs(history)
    outcomes = []
    for label,epoch in selections.items():
        path = trainer.checkpoint_path(epoch)
        alias = trainer.directory/f'{label}.pt'
        if alias.exists():
            assert hash_file(alias)==hash_file(path)
        else:
            shutil.copy2(path,alias)
        trainer.load_checkpoint(epoch)
        parts = []
        for split,loader in loaders.items():
            pred = trainer.predict(loader)
            pred['safe_split'] = split
            pred['epoch'] = epoch
            metric = rank_metrics(pred)
            record = history.loc[history.epoch.eq(epoch)].iloc[0]
            expected = {k:record[k if split=='validation' else f'train_{k}'] for k in metric}
            np.testing.assert_allclose(list(metric.values()),list(expected.values()),rtol=1e-9,atol=1e-10,equal_nan=True)
            mse = np.mean((pred.raw_score-pred[TARGET])**2)
            np.testing.assert_allclose(mse,record['Validation_MSE' if split=='validation' else 'Train_MSE'],rtol=1e-9,atol=1e-10)
            parts.append(pred)
        pd.concat(parts,ignore_index=True).to_csv(trainer.directory/f'{label}_predictions.csv',index=False)
        outcomes.append({'model':trainer.name,'selection':label,'epoch':epoch,
                         'checkpoint':str(alias.relative_to(trainer.directory.parent)),'sha256':hash_file(alias),
                         **history.loc[history.epoch.eq(epoch)].iloc[0].to_dict()})
    return outcomes


def run(out=OUTPUT, device='mps'):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())['training'] | {'device':device,'evaluation_batch_size':512}
    assert config['max_epochs']==100
    torch.set_num_threads(2)
    frozen = [M4_ROOT/'M4_200.txt', M4_ROOT/'sample_predictions.csv', HIERARCHICAL/'ranked_predictions.csv',
              HIERARCHICAL/'overall_metrics.csv', STOCK_FEATURES]
    before = {str(p):hash_file(p) for p in frozen}
    data = ExposureNeuralData(include_test=False)
    assert set(data.panel.safe_split)=={'train','validation'}
    assert data.panel.label_end_date.le(pd.Timestamp('2024-12-31')).all()
    manifest = {'models':['M8','M9'],'configuration':config,'preprocessing':data.preprocessing_state(),
                'primary_selection':'best_hierarchical_rankic','ties':'earlier epoch','validation_year':2024,
                'test_labels_loaded':False,'frozen_sha256':before,'counts':data.panel.safe_split.value_counts().to_dict(),
                'torch_version':str(torch.__version__)}
    manifest_path = out/'experiment_config.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==manifest
    else:
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    loaders = {split:make_loader(data,split,config,evaluation=True) for split in ('train','validation')}
    all_outcomes = []
    for name in ('M8','M9'):
        trainer = NeuralRankTrainer(data,name,out/name,config)
        prior = sorted(trainer.directory.glob('epoch_[0-9][0-9][0-9].pt'))
        if prior:
            trainer.load_checkpoint(int(prior[-1].stem.split('_')[-1]))
        print(f'{name}: device={trainer.device}, resume epoch={trainer.completed_epoch}, samples=31720/8871',flush=True)
        trainer.fit()
        all_outcomes.extend(export_checkpoints(trainer,loaders))
        pd.DataFrame(all_outcomes).to_csv(out/'selected_checkpoints.csv',index=False)
        print(f'{name}: completed 100 epochs and exported selections',flush=True)
    assert before=={str(p):hash_file(p) for p in frozen}
    (out/'training_audit.json').write_text(json.dumps({'passed':True,'test_labels_loaded':False,'device':device,
          'models':{'M8':100,'M9':100},'frozen_sources_unchanged':True,'sample_counts':manifest['counts']},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--device',default='mps')
    args=parser.parse_args()
    run(args.output,args.device)

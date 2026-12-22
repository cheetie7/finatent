"""Inference-only LightGBM process, isolated from the PyTorch OpenMP runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def predict(panel,config,models_path):
    assert lgb.__version__==config['library_version']
    meta=['stock_id','prediction_date','label_end_date','forward_return_60','rank_target_49','commodity_count']
    predictions=panel[meta].copy()
    for spec in config['model_files']:
        model=spec['model'];path=models_path/spec['model_path'];features=config['feature_sets'][model]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['model_sha256']
        booster=lgb.Booster(model_file=str(path))
        assert booster.num_trees()==200 and booster.feature_name()==features and len(features)==spec['features']
        x=np.ascontiguousarray(panel[features].to_numpy(float))
        scores=booster.predict(x,num_iteration=200,num_threads=config['parameters']['num_threads'])
        assert len(scores)==len(panel) and np.isfinite(scores).all()
        predictions[f'{model}_score']=scores
        print(f'PREDICT {model}: {len(features)} frozen inputs, 200 trees, {len(scores)} samples',flush=True)
    return predictions


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('panel',type=Path);parser.add_argument('config',type=Path);parser.add_argument('models',type=Path);parser.add_argument('output',type=Path)
    a=parser.parse_args();result=predict(pd.read_parquet(a.panel),json.loads(a.config.read_text()),a.models);result.to_parquet(a.output,index=False)

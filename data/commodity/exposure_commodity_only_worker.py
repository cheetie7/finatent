"""Fit only the two commodity-feature LightGBM models in an isolated process."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def run(train, config, out):
    assert train.safe_split.eq('train').all() and len(train)==31720
    assert list(config['feature_sets'])==['M4','M5'] and config['num_boost_round']==200
    assert config['early_stopping_rounds'] is None
    params=config['parameters'];target=train[config['target']].to_numpy(float);records=[];gain=[];histories=[]
    for model,features in config['feature_sets'].items():
        matrix=np.ascontiguousarray(train[features].to_numpy(float));assert np.isfinite(target).all() and not np.isinf(matrix).any()
        dataset=lgb.Dataset(matrix,label=target,feature_name=features);history={}
        print(f'TRAIN {model}: {len(features)} factors, {len(matrix)} training samples, fixed 200 rounds',flush=True)
        booster=lgb.train(dict(params),dataset,num_boost_round=200,valid_sets=[dataset],valid_names=['train'],callbacks=[lgb.record_evaluation(history),lgb.log_evaluation(50)])
        assert booster.num_trees()==200 and len(history['train']['l2'])==200
        path=out/f'{model}_200.txt';booster.save_model(str(path),num_iteration=200)
        restored=lgb.Booster(model_file=str(path));assert restored.num_trees()==200 and restored.feature_name()==features
        prediction=restored.predict(matrix,num_iteration=200,num_threads=params['num_threads']);np.testing.assert_array_equal(prediction,booster.predict(matrix,num_iteration=200,num_threads=params['num_threads']))
        mse=float(np.mean((prediction-target)**2));assert np.isclose(mse,history['train']['l2'][-1],rtol=1e-7,atol=1e-8)
        records.append({'model':model,'features':len(features),'num_trees':200,'train_rank_mse':mse,'model_path':path.name,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        gains=restored.feature_importance(importance_type='gain',iteration=200);assert gains.sum()>0
        gain.extend({'model':model,'feature':f,'gain':float(v),'gain_share':float(v/gains.sum())} for f,v in zip(features,gains))
        histories.extend({'model':model,'iteration':i+1,'train_rank_mse':v} for i,v in enumerate(history['train']['l2']))
    pd.DataFrame(records).to_csv(out/'model_manifest.csv',index=False);pd.DataFrame(gain).to_csv(out/'feature_importance.csv',index=False);pd.DataFrame(histories).to_csv(out/'training_history.csv',index=False)
    (out/'library_version.json').write_text(json.dumps({'lightgbm_version':lgb.__version__}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('train',type=Path);parser.add_argument('config',type=Path);parser.add_argument('output',type=Path)
    a=parser.parse_args();run(pd.read_parquet(a.train),json.loads(a.config.read_text()),a.output)

"""Train the three full LightGBM boosters and export prefix predictions in an isolated process."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def run(panel, config, output, temporary):
    params=config['parameters'];rounds=config['num_boost_round'];target=config['target']
    train=panel[panel.safe_split.eq('train')];val=panel[panel.safe_split.eq('validation')]
    ytr=train[target].to_numpy(float);yval=val[target].to_numpy(float)
    assert len(train)==31720 and len(val)==8871
    records=[];models=[];important=[]
    for model,features in config['feature_sets'].items():
        xtr=np.ascontiguousarray(train[features].to_numpy(float));xval=np.ascontiguousarray(val[features].to_numpy(float))
        dtrain=lgb.Dataset(xtr,label=ytr,feature_name=features)
        dval=lgb.Dataset(xval,label=yval,reference=dtrain,feature_name=features)
        history={}
        print(f'TRAIN {model} for all {rounds} rounds',flush=True)
        booster=lgb.train(dict(params),dtrain,num_boost_round=rounds,valid_sets=[dtrain,dval],valid_names=['train','validation'],
                          callbacks=[lgb.record_evaluation(history),lgb.log_evaluation(50)])
        assert booster.num_trees()==rounds and len(history['validation']['l2'])==rounds
        path=output/f'{model}_200.txt';booster.save_model(str(path),num_iteration=rounds)
        restored=lgb.Booster(model_file=str(path));assert restored.num_trees()==rounds and restored.feature_name()==features
        predictions=np.empty((rounds,len(val)),np.float64)
        # Evaluate the identical full booster at each prefix. No refit or model selection here.
        for iteration in range(1,rounds+1):
            train_pred=restored.predict(xtr,num_iteration=iteration,num_threads=params['num_threads'])
            val_pred=restored.predict(xval,num_iteration=iteration,num_threads=params['num_threads'])
            assert np.isfinite(train_pred).all() and np.isfinite(val_pred).all()
            if iteration in (1,5,20,50,100,200):
                np.testing.assert_array_equal(val_pred,booster.predict(xval,num_iteration=iteration,num_threads=params['num_threads']))
            predictions[iteration-1]=val_pred
            train_mse=float(np.mean((train_pred-ytr)**2));validation_mse=float(np.mean((val_pred-yval)**2))
            np.testing.assert_allclose([train_mse,validation_mse],[history['train']['l2'][iteration-1],history['validation']['l2'][iteration-1]],rtol=1e-7,atol=1e-8)
            records.append({'model':model,'iteration':iteration,'Train_rank_MSE':train_mse,'Validation_rank_MSE':validation_mse})
            if iteration in config['importance_iterations']:
                gain=restored.feature_importance(importance_type='gain',iteration=iteration)
                assert gain.sum()>0 and np.isfinite(gain).all()
                for feature,value in zip(features,gain):
                    important.append({'model':model,'iteration':iteration,'feature':feature,'group':config['feature_groups'][feature],
                                      'gain':float(value),'gain_share':float(value/gain.sum())})
            if iteration%50==0:print(f'EVALUATED {model} {iteration}/{rounds}',flush=True)
        np.save(temporary/f'{model}_validation_scores.npy',predictions)
        models.append({'model':model,'features':len(features),'num_trees':restored.num_trees(),'model_path':path.name,
                       'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(records).to_parquet(temporary/'mse_by_round.parquet',index=False)
    pd.DataFrame(important).to_parquet(temporary/'importance.parquet',index=False)
    pd.DataFrame(models).to_parquet(temporary/'models.parquet',index=False)
    (temporary/'version.json').write_text(json.dumps({'lightgbm_version':lgb.__version__}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('panel',type=Path);parser.add_argument('config',type=Path);parser.add_argument('output',type=Path);parser.add_argument('temporary',type=Path)
    args=parser.parse_args();run(pd.read_parquet(args.panel),json.loads(args.config.read_text()),args.output,args.temporary)

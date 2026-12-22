"""LightGBM-only worker. Keep the OpenMP runtime isolated from the PyTorch data pipeline."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def train_models(panel, root, config):
    FEATURES={name:tuple(fields) for name,fields in config["feature_sets"].items()}
    MODELS=tuple(FEATURES)
    PARAMS=config["parameters"];MAX_ROUNDS=config["num_boost_round"];PATIENCE=config["early_stopping_rounds"]
    TARGET=config["target"];KEYS=["stock_id","prediction_date"]
    feature_groups=config["feature_groups"]
    train=panel[panel.safe_split.eq('train')].copy()
    val=panel[panel.safe_split.eq('validation')].copy()
    assert len(train)==31720 and len(val)==8871
    results=panel[KEYS+['safe_split','label_end_date','forward_return_60',TARGET]].copy()
    records=[];histories=[];importance=[]
    for model,features in FEATURES.items():
        xtr=np.ascontiguousarray(train[list(features)].to_numpy(dtype=np.float64))
        xval=np.ascontiguousarray(val[list(features)].to_numpy(dtype=np.float64))
        ytr,yval=train[TARGET].to_numpy(float),val[TARGET].to_numpy(float)
        dtrain=lgb.Dataset(xtr,label=ytr,feature_name=list(features),free_raw_data=True)
        dval=lgb.Dataset(xval,label=yval,reference=dtrain,feature_name=list(features),free_raw_data=True)
        history={}
        print(f'TRAIN {model}: {len(features)} features, N_train={len(train)}, N_val={len(val)}',flush=True)
        booster=lgb.train(dict(PARAMS),dtrain,num_boost_round=MAX_ROUNDS,valid_sets=[dtrain,dval],valid_names=['train','validation'],
                          callbacks=[lgb.early_stopping(PATIENCE,first_metric_only=True,verbose=True),lgb.record_evaluation(history),lgb.log_evaluation(25)])
        best=booster.best_iteration
        assert 1<=best<=MAX_ROUNDS and best==int(np.argmin(history['validation']['l2']))+1
        assert len(history['validation']['l2'])==MAX_ROUNDS or len(history['validation']['l2'])-best==PATIENCE
        model_file=root/f'{model}.txt';booster.save_model(str(model_file),num_iteration=best)
        restored=lgb.Booster(model_file=str(model_file));assert restored.num_trees()==best and restored.feature_name()==list(features)
        for split,source,matrix in [('train',train,xtr),('validation',val,xval)]:
            pred=booster.predict(matrix,num_iteration=best,num_threads=PARAMS['num_threads'])
            restored_pred=restored.predict(matrix,num_iteration=best,num_threads=PARAMS['num_threads'])
            np.testing.assert_array_equal(pred,restored_pred)
            assert len(pred)==len(source) and np.isfinite(pred).all()
            results.loc[source.index,f'{model}_score']=pred
        val_pred=results.loc[val.index,f'{model}_score'].to_numpy(float)
        mse=float(np.mean((val_pred-yval)**2));assert np.isclose(mse,history['validation']['l2'][best-1],rtol=1e-7,atol=1e-8)
        records.append({'model':model,'features':len(features),'best_iteration':best,'completed_iterations':len(history['validation']['l2']),
                        'train_rank_mse':float(np.mean((results.loc[train.index,f'{model}_score'].to_numpy(float)-ytr)**2)),
                        'validation_rank_mse':mse,'model_path':model_file.name,'model_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest()})
        histories.extend({'model':model,'iteration':i+1,'train_rank_mse':tr,'validation_rank_mse':va} for i,(tr,va) in enumerate(zip(history['train']['l2'],history['validation']['l2'])))
        gains=restored.feature_importance(importance_type='gain',iteration=best);total=gains.sum()
        assert total>0 and np.isfinite(gains).all() and len(gains)==len(features)
        for feature,gain in zip(features,gains):
            group=feature_groups[feature]
            importance.append({'model':model,'feature':feature,'group':group,'gain':float(gain),'gain_share':float(gain/total)})
        print(f'COMPLETE {model}: best={best}, validation rank MSE={mse:.6f}',flush=True)
    assert not results.duplicated(KEYS).any() and results[[f'{m}_score' for m in MODELS]].notna().all().all()
    return results,pd.DataFrame(records),pd.DataFrame(histories),pd.DataFrame(importance)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('config',type=Path);parser.add_argument('output',type=Path);parser.add_argument('results',type=Path)
    args=parser.parse_args()
    config=json.loads(args.config.read_text());panel=pd.read_parquet(args.input)
    predictions,training,history,importance=train_models(panel,args.output,config)
    for name,frame in [('predictions',predictions),('training',training),('history',history),('importance',importance)]:frame.to_parquet(args.results/f'{name}.parquet',index=False)
    (args.results/'version.json').write_text(json.dumps({'lightgbm_version':lgb.__version__}))

"""Fixed-prefix, validation-only model-selection diagnostic for M1/M2/M3."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_lightgbm_experiment import (OUTPUT as PREVIOUS, SOURCE, PARAMS, FEATURES, MODELS,
    COMPARISONS, TARGET, STOCK_MOM, KEYS, FACTOR_COLUMNS, FEATURE_COLUMNS, MARKET_FACTORS, prepare_panel, top_mean_with_ties, hash_file)
from data.commodity.exposure_single_factor_analysis import correlation

OUTPUT=Path('experiments/commodity_v2/exposure_lightgbm_rounds_seed42')
ROUNDS=200
FIXED=(1,5,10,20,30,50,100,150,200)
IMPORTANCE=(5,20,50,100,200)
CHANGED={'feature_fraction':1.,'bagging_fraction':1.,'bagging_freq':0}
METRICS=['Mean_RankIC','RankICIR','Validation_rank_MSE','Top5_excess','Top10_excess','mean_unique_scores']
GROUPS=('Traditional','Fundamental','State','Exposure')


def check_previous(panel,previous):
    config=json.loads((previous/'experiment_config.json').read_text())
    assert config['parameters']==PARAMS and config['feature_sets']=={m:list(fs) for m,fs in FEATURES.items()}
    assert config['target']==TARGET and config['num_boost_round']==500 and config['early_stopping_rounds']==30
    old=pd.read_csv(previous/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    cols=KEYS+['safe_split','label_end_date','forward_return_60',TARGET]
    lhs=old[cols].sort_values(KEYS).reset_index(drop=True);rhs=panel[cols].sort_values(KEYS).reset_index(drop=True)
    assert len(lhs)==len(rhs)==40591 and not lhs.duplicated(KEYS).any()
    pd.testing.assert_frame_equal(lhs,rhs,check_dtype=False,check_exact=True)
    for spec in config['model_files']:assert hash_file(previous/spec['model_path'])==spec['model_sha256']
    return config


def top_excess_by_round(scores, returns, k):
    """Vectorized form of the previous top-K rule, weighting ties equally at each cutoff."""
    threshold=np.partition(scores,-k,axis=1)[:,-k,None]
    above=scores>threshold;ties=scores==threshold
    slots=k-above.sum(axis=1)
    weights=above+ties*(slots/ties.sum(axis=1))[:,None]
    np.testing.assert_allclose(weights.sum(axis=1),k,atol=1e-12)
    return weights@returns/k-returns.mean()


def date_metrics(scores,returns):
    """Rows are iterations and columns are the same stocks on one prediction day."""
    sorted_scores=np.sort(scores,axis=1)
    unique=1+np.count_nonzero(np.diff(sorted_scores,axis=1),axis=1)
    ranks=pd.DataFrame(scores).rank(axis=1,method='average').to_numpy(float)
    target_ranks=pd.Series(returns).rank(method='average').to_numpy(float)
    centered=ranks-ranks.mean(axis=1,keepdims=True);target=target_ranks-target_ranks.mean()
    denominator=np.sqrt(np.sum(centered**2,axis=1)*np.dot(target,target))
    rank=np.divide(centered@target,denominator,out=np.full(len(scores),np.nan),where=denominator>0)
    rank=np.clip(rank,-1,1)
    return rank,unique,top_excess_by_round(scores,returns,5),top_excess_by_round(scores,returns,10)


def evaluate_prefixes(validation,scores,model):
    assert scores.shape==(ROUNDS,len(validation)) and np.isfinite(scores).all()
    rank=[];unique=[];top5=[];top10=[]
    for day,g in validation.groupby('prediction_date',sort=True):
        indexes=g.index.to_numpy();returns=g.forward_return_60.to_numpy(float);x=scores[:,indexes]
        r,n,t5,t10=date_metrics(x,returns)
        # Check the optimized evaluation against the existing previous-experiment scalar implementations.
        for iteration in FIXED:
            i=iteration-1
            expected=correlation(pd.Series(x[i]).rank(method='average'),pd.Series(returns).rank(method='average'))
            np.testing.assert_allclose(r[i],expected,rtol=1e-12,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose([t5[i],t10[i]],[top_mean_with_ties(x[i],returns,5)[0]-returns.mean(),top_mean_with_ties(x[i],returns,10)[0]-returns.mean()],rtol=1e-12,atol=1e-12)
        rank.append(r);unique.append(n);top5.append(t5);top10.append(t10)
    r=np.vstack(rank);n=np.vstack(unique);t5=np.vstack(top5);t10=np.vstack(top10)
    valid=np.isfinite(r);count=valid.sum(axis=0);assert (count>0).all()
    avg=np.nanmean(r,axis=0);std=np.nanstd(r,axis=0,ddof=1)
    result=pd.DataFrame({'model':model,'iteration':np.arange(1,ROUNDS+1),'Mean_RankIC':avg,'RankIC_std':std,
                         'RankICIR':np.divide(avg,std,out=np.full(ROUNDS,np.nan),where=std>1e-12),'RankIC_positive_rate':((r>0)&valid).sum(axis=0)/count,
                         'valid_rankic_dates':count,'prediction_dates':len(r),'mean_unique_scores':n.mean(axis=0),'Top5_excess':t5.mean(axis=0),'Top10_excess':t10.mean(axis=0)})
    assert result.prediction_dates.eq(182).all()
    return result


def fixed_comparisons(trajectory):
    fixed=trajectory[trajectory.iteration.isin(FIXED)].copy().sort_values(['iteration','model'])
    rows=[]
    for iteration,g in fixed.groupby('iteration'):
        g=g.set_index('model')
        for later,earlier in COMPARISONS:
            row={'iteration':iteration,'comparison':f'{later}-{earlier}'}
            for metric in METRICS:row[f'{metric}_change']=g.loc[later,metric]-g.loc[earlier,metric]
            rows.append(row)
    comparisons=pd.DataFrame(rows);wins=[]
    for comparison,g in comparisons.groupby('comparison',sort=False):
        row={'comparison':comparison,'fixed_iterations':len(g)}
        for metric in METRICS:
            delta=g[f'{metric}_change'];is_win=delta.lt(-1e-12) if metric=='Validation_rank_MSE' else delta.gt(1e-12)
            row[f'{metric}_wins']=int(is_win.sum());row[f'{metric}_ties']=int(delta.abs().le(1e-12).sum())
            row[f'{metric}_mean_change']=delta.mean()
        wins.append(row)
    return fixed,comparisons,pd.DataFrame(wins)


def selection(trajectory):
    rows=[]
    for model,g in trajectory.groupby('model',sort=True):
        g=g.sort_values('iteration')
        for criterion,metric,ascending in [('A_Min_Validation_MSE','Validation_rank_MSE',True),('B_Max_Validation_RankIC','Mean_RankIC',False)]:
            r=g.sort_values([metric,'iteration'],ascending=[ascending,True]).iloc[0]
            rows.append({'criterion':criterion,'model':model,'best_iteration':int(r.iteration),**{c:r[c] for c in ['Train_rank_MSE',*METRICS]}})
    return pd.DataFrame(rows)


def importance_group_shares(importance):
    rows=[]
    for (model,iteration),g in importance.groupby(['model','iteration'],sort=True):
        for group in GROUPS:
            subset=g[g.group.eq(group)];rows.append({'model':model,'iteration':iteration,'group':group,'features':len(subset),'gain':subset.gain.sum(),'gain_share':subset.gain_share.sum()})
    result=pd.DataFrame(rows);np.testing.assert_allclose(result.groupby(['model','iteration']).gain_share.sum(),1,atol=1e-12)
    return result


def run(source=SOURCE,previous=PREVIOUS,out=OUTPUT):
    source,previous,out=Path(source),Path(previous),Path(out)
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    source_paths=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths}
    old_paths=[previous/'experiment_config.json',previous/'sample_predictions.csv',*[previous/f'{m}.txt' for m in MODELS]]
    old_hashes={str(p):hash_file(p) for p in old_paths}
    panel,_,_=prepare_panel(source);old=check_previous(panel,previous)
    val=panel[panel.safe_split.eq('validation')].reset_index(drop=True)
    params=old['parameters']|CHANGED
    assert {k for k in params if params[k]!=old['parameters'][k]}==set(CHANGED)
    feature_groups={f:('Traditional' if f in (*FACTOR_COLUMNS,STOCK_MOM) else 'Fundamental' if f in FEATURE_COLUMNS else 'State' if f in MARKET_FACTORS else 'Exposure') for f in FEATURES['M3']}
    config={'version':'exposure_lightgbm_rounds_seed42','parameters':params,'num_boost_round':ROUNDS,'early_stopping_rounds':None,
            'feature_sets':old['feature_sets'],'target':TARGET,'feature_groups':feature_groups,'importance_iterations':list(IMPORTANCE),
            'fixed_iterations':list(FIXED),'source':str(source),'previous':str(previous),'previous_hashes':old_hashes,'selection_tie_policy':'earliest iteration on exact tie',
            'top_k_tie_policy':'same fractional cutoff weights as previous experiment'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.rounds_',dir=out.parent) as temp:
        work=Path(temp);stage=work/'results';stage.mkdir()
        panel.to_parquet(work/'panel.parquet',index=False);(work/'config.json').write_text(json.dumps(config,indent=2))
        subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_rounds_worker',str(work/'panel.parquet'),str(work/'config.json'),str(stage),str(work)],check=True)
        mse=pd.read_parquet(work/'mse_by_round.parquet');importance=pd.read_parquet(work/'importance.parquet');models=pd.read_parquet(work/'models.parquet')
        stats=[]
        for model in MODELS:
            scores=np.load(work/f'{model}_validation_scores.npy');stats.append(evaluate_prefixes(val,scores,model));print(f'RANK EVALUATION complete: {model}',flush=True)
        trajectory=mse.merge(pd.concat(stats,ignore_index=True),on=['model','iteration'],validate='one_to_one').sort_values(['model','iteration'])
        assert len(trajectory)==3*ROUNDS and not trajectory.duplicated(['model','iteration']).any()
        fixed,comparisons,wins=fixed_comparisons(trajectory);selected=selection(trajectory);shares=importance_group_shares(importance)
        stability=[]
        for m,g in trajectory.groupby('model',sort=True):
            row={'model':m,'rounds':len(g)}
            for metric in ('Mean_RankIC','Top5_excess','Top10_excess'):
                row.update({f'{metric}_positive_rounds':int(g[metric].gt(0).sum()),f'{metric}_min':g[metric].min(),f'{metric}_median':g[metric].median(),f'{metric}_max':g[metric].max()})
            stability.append(row)
        for r in models.itertuples(index=False):assert r.num_trees==ROUNDS and hash_file(stage/r.model_path)==r.model_sha256
        assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths} and old_hashes=={p:hash_file(Path(p)) for p in old_hashes}
        tables={'round_metrics':trajectory,'fixed_round_metrics':fixed,'fixed_round_comparisons':comparisons,'fixed_round_wins':wins,'selection_comparison':selected,
                'feature_importance':importance,'importance_by_group':shares,'trajectory_stability':pd.DataFrame(stability),'model_manifest':models}
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        version=json.loads((work/'version.json').read_text())['lightgbm_version'];assert version==old['library_version']
        config['library_version']=version;config['model_files']=models.to_dict('records')
        (stage/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
        audit={'passed':True,'trained_models':3,'trees_per_model':ROUNDS,'train_samples':31720,'validation_samples':8871,'validation_dates':182,'identical_old_keys_and_labels':True,
               'identical_feature_lists':True,'old_artifact_hashes_unchanged':True,'source_metadata_unchanged':True,'2025_labels_loaded':False,'complete_prefix_evaluations':600,
               'model_reload_prefix_predictions_verified':True,'daily_rank_and_topk_scalar_equivalence_checked':True,'early_stopping':False}
        (stage/'experiment_audit.json').write_text(json.dumps(audit,indent=2)+'\n');stage.rename(out)
    print(selected.to_string(index=False),flush=True);print(wins.to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--previous',type=Path,default=PREVIOUS);parser.add_argument('--output',type=Path,default=OUTPUT)
    a=parser.parse_args();run(a.source,a.previous,a.output)

"""Three fixed LightGBM rank-target ablations on the exposure V1 stock panel."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import subprocess
import sys
import numpy as np
import pandas as pd

from data.commodity.exposure_factors import (OUTPUT as SOURCE, FACTOR_COLUMNS, FEATURE_COLUMNS,
    MARKET_FACTORS, EXPOSURE_FACTORS, hash_file)
from data.commodity.exposure_single_factor_analysis import (load_research, fixed_dates, cross_section,
    quintiles, nw_hac, KEYS, MOMENTUM, GROUPS, MIN_STOCKS, MIN_COMMODITY_STOCKS)

OUTPUT = Path('experiments/commodity_v2/exposure_lightgbm_seed42')
STOCK_MOM = 'stock_mom_20'
BASELINE = tuple(FACTOR_COLUMNS) + tuple(FEATURE_COLUMNS) + (STOCK_MOM,)
FEATURES = {'M1':BASELINE,'M2':BASELINE+MARKET_FACTORS,'M3':BASELINE+MARKET_FACTORS+EXPOSURE_FACTORS}
MODELS = tuple(FEATURES)
COMPARISONS = (('M2','M1'),('M3','M2'),('M3','M1'))
PARAMS = {'objective':'regression','metric':'l2','learning_rate':.03,'num_leaves':15,'max_depth':4,
          'min_data_in_leaf':200,'feature_fraction':.8,'bagging_fraction':.8,'bagging_freq':1,
          'lambda_l1':.1,'lambda_l2':1.,'seed':42,'device_type':'cpu','num_threads':4,
          'deterministic':True,'force_col_wise':True,'verbosity':-1}
MAX_ROUNDS = 500
PATIENCE = 30
TARGET = 'rank_target_49'


def rank_targets(panel):
    """Rank in the currently eligible mapped stock/date cross-section, not the 66-stock source."""
    assert not panel.duplicated(KEYS).any() and np.isfinite(panel.forward_return_60).all()
    g=panel.groupby('prediction_date').forward_return_60
    n=g.transform('size')
    assert n.ge(2).all()
    return 2*(g.rank(method='average',ascending=True)-1)/(n-1)-1


def prepare_panel(source=SOURCE):
    panel,pair,sessions=load_research(source)
    panel=panel.rename(columns={MOMENTUM:STOCK_MOM})
    panel[TARGET]=rank_targets(panel)
    assert panel[TARGET].between(-1,1).all() and np.allclose(panel.groupby('prediction_date')[TARGET].mean(),0,atol=1e-12)
    assert [len(FEATURES[m]) for m in MODELS]==[19,24,29]
    assert len(set(FEATURES['M3']))==29 and all(c in panel for c in FEATURES['M3'])
    assert not np.isinf(panel[list(FEATURES['M3'])].to_numpy(float)).any()
    return panel,pair,sessions


def model_matrix(panel, model):
    return np.ascontiguousarray(panel[list(FEATURES[model])].to_numpy(dtype=np.float64))


def train_models(panel, root):
    feature_groups={f:('Traditional' if f in (*FACTOR_COLUMNS,STOCK_MOM) else 'Fundamental' if f in FEATURE_COLUMNS else 'State' if f in MARKET_FACTORS else 'Exposure') for f in FEATURES['M3']}
    config={'feature_sets':{m:list(fs) for m,fs in FEATURES.items()},'parameters':PARAMS,'num_boost_round':MAX_ROUNDS,
            'early_stopping_rounds':PATIENCE,'target':TARGET,'feature_groups':feature_groups}
    with TemporaryDirectory(prefix='lightgbm_worker_',dir=root.parent) as temp:
        temp=Path(temp);panel.to_parquet(temp/'panel.parquet',index=False)
        (temp/'config.json').write_text(json.dumps(config,indent=2))
        subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_worker',str(temp/'panel.parquet'),
                        str(temp/'config.json'),str(root),str(temp)],check=True)
        results,training,history,importance=(pd.read_parquet(temp/f'{name}.parquet') for name in ('predictions','training','history','importance'))
        version=json.loads((temp/'version.json').read_text())['lightgbm_version']
    expected=panel[KEYS+['safe_split','label_end_date','forward_return_60',TARGET]].reset_index(drop=True)
    pd.testing.assert_frame_equal(results[expected.columns],expected,check_exact=True)
    for row in training.itertuples(index=False):assert hash_file(root/row.model_path)==row.model_sha256
    return results,training,history,importance,version


def top_mean_with_ties(scores,returns,k):
    """At the cutoff, equal scores share the remaining top-K weight equally."""
    scores=np.asarray(scores,float);returns=np.asarray(returns,float)
    assert len(scores)==len(returns) and 0<k<=len(scores) and np.isfinite(scores).all() and np.isfinite(returns).all()
    threshold=np.partition(scores,-k)[-k]
    above=scores>threshold;ties=scores==threshold
    remaining=k-int(above.sum())
    weights=np.where(above,1.,np.where(ties,remaining/ties.sum(),0.))
    assert np.isclose(weights.sum(),k)
    return float(np.dot(weights,returns)/k),int(ties.sum()),remaining


def tie_neutral_quintiles(scores,returns):
    """Expected quintile returns under equal allocation of stocks tied at rank cutoffs."""
    scores=np.asarray(scores,float);returns=np.asarray(returns,float)
    order=np.argsort(scores,kind='stable');sorted_scores=scores[order];sorted_returns=returns[order]
    _,starts,counts=np.unique(sorted_scores,return_index=True,return_counts=True)
    ends=starts+counts
    block_means=np.add.reduceat(sorted_returns,starts)/counts
    sizes=np.full(5,len(scores)//5,dtype=int);sizes[:len(scores)%5]+=1
    bounds=np.r_[0,np.cumsum(sizes)]
    values=[]
    for i in range(5):
        overlap=np.maximum(0,np.minimum(ends,bounds[i+1])-np.maximum(starts,bounds[i]))
        assert overlap.sum()==sizes[i] and sizes[i]>0
        values.append(float(np.dot(overlap,block_means)/sizes[i]))
    result=dict(zip([f'tie_neutral_{q}' for q in GROUPS],values))
    result['tie_neutral_Q5_minus_Q1']=values[-1]-values[0]
    return result


def daily_evaluation(predictions,sessions):
    anchors=fixed_dates(sessions,'Validation')
    rows=[]
    val=predictions[predictions.safe_split.eq('validation')]
    assert set(anchors)<=set(val.prediction_date)
    for day,g in val.groupby('prediction_date',sort=True):
        assert len(g)>=MIN_STOCKS
        target=g[TARGET].to_numpy(float);returns=g.forward_return_60.to_numpy(float);pool=returns.mean()
        for model in MODELS:
            score_col=f'{model}_score';score=g[score_col].to_numpy(float)
            row,_,_=cross_section(g,score_col,MIN_STOCKS)
            grouped=quintiles(score,returns,MIN_STOCKS)
            top5,ties5,slots5=top_mean_with_ties(score,returns,5);top10,ties10,slots10=top_mean_with_ties(score,returns,10)
            rows.append({'prediction_date':day,'model':model,'nonoverlap':day in anchors,'pool_stocks':len(g),**row,
                         'rank_mse':float(np.mean((score-target)**2)),'zero_rank_mse':float(np.mean(target**2)),**grouped,**tie_neutral_quintiles(score,returns),
                         'Top5':top5,'Top10':top10,'Pool':float(pool),'Top5_excess':top5-pool,'Top10_excess':top10-pool,
                         'top5_cutoff_ties':ties5,'top5_remaining_slots':slots5,'top10_cutoff_ties':ties10,'top10_remaining_slots':slots10})
    return pd.DataFrame(rows)


def overall_metrics(daily,training):
    rows=[]
    best=training.set_index('model').best_iteration
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for model,g in frame.groupby('model',sort=True):
            valid=g[g.RankIC.notna()];mean=valid.RankIC.mean();std=valid.RankIC.std(ddof=1)
            group=g[g.group_status.eq('ok')]
            rows.append({'sampling':sampling,'model':model,'samples':int(g.pool_stocks.sum()),'prediction_dates':len(g),'valid_rankic_dates':len(valid),
                         'Mean_IC':valid.IC.mean(),'Mean_RankIC':mean,'RankIC_std':std,'RankICIR':mean/std if pd.notna(std) and std>1e-12 else np.nan,
                         'RankIC_positive_rate':valid.RankIC.gt(0).mean() if len(valid) else np.nan,
                         'rank_mse':float(np.average(g.rank_mse,weights=g.pool_stocks)),'zero_rank_mse':float(np.average(g.zero_rank_mse,weights=g.pool_stocks)),
                         'random_expected_RankIC':0.,'best_iteration':best[model], 'valid_quintile_dates':len(group),
                         **{q:group[q].mean() for q in GROUPS+['Q5_minus_Q1']},**{q:g[q].mean() for q in ['Top5','Top10','Pool','Top5_excess','Top10_excess',*[f'tie_neutral_{q}' for q in GROUPS+['Q5_minus_Q1']]]}})
    return pd.DataFrame(rows)


def paired_gains(daily,sessions):
    rows=[];details=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for later,earlier in COMPARISONS:
            left=frame[frame.model.eq(earlier)].set_index('prediction_date');right=frame[frame.model.eq(later)].set_index('prediction_date')
            assert left.index.equals(right.index) and left.pool_stocks.equals(right.pool_stocks)
            deltas=right[['RankIC','rank_mse','Top5_excess','Top10_excess']]-left[['RankIC','rank_mse','Top5_excess','Top10_excess']]
            valid=deltas.RankIC.dropna();comparison=f'{later}-{earlier}'
            row={'sampling':sampling,'comparison':comparison,'RankIC_change':valid.mean(),'rank_mse_change':float(np.average(deltas.rank_mse,weights=left.pool_stocks)),
                 'Top5_excess_change':deltas.Top5_excess.mean(),'Top10_excess_change':deltas.Top10_excess.mean(),
                 'paired_valid_rankic_dates':len(valid),'daily_rankic_improvement_rate':valid.gt(0).mean() if len(valid) else np.nan,
                 'improved_dates':int(valid.gt(0).sum()),'worsened_dates':int(valid.lt(0).sum()),'tied_dates':int(valid.eq(0).sum())}
            if sampling=='overlapping':row.update(nw_hac(deltas.RankIC,deltas.index,sessions))
            rows.append(row)
            if sampling=='overlapping':details.append(deltas.reset_index().assign(comparison=comparison,nonoverlap=left.nonoverlap.to_numpy(),pool_stocks=left.pool_stocks.to_numpy()))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def commodity_evaluation(pair,predictions,sessions):
    val=predictions[predictions.safe_split.eq('validation')]
    joined=pair[pair.safe_split.eq('validation')][KEYS+['commodity_id']].merge(val,on=KEYS,how='inner',validate='many_to_one')
    assert not joined.duplicated(KEYS+['commodity_id']).any()
    dates=val.prediction_date.sort_values().unique();anchors=fixed_dates(sessions,'Validation')
    rows=[]
    for c,own in joined.groupby('commodity_id',sort=True):
        by_date={d:g for d,g in own.groupby('prediction_date')};empty=own.iloc[:0]
        for d in dates:
            g=by_date.get(d,empty)
            for model in MODELS:
                row,_,_=cross_section(g,f'{model}_score',MIN_COMMODITY_STOCKS)
                rows.append({'commodity':c,'prediction_date':d,'model':model,'nonoverlap':d in anchors,**row})
    daily=pd.DataFrame(rows);summary=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for c,g in frame.groupby('commodity',sort=True):
            pivot=g.pivot(index='prediction_date',columns='model',values='RankIC')
            result={'sampling':sampling,'commodity':c,'prediction_dates':len(pivot),'max_group_stocks':int(g.valid_stocks.max())}
            for m in MODELS:
                result[f'{m}_RankIC']=pivot[m].mean();result[f'{m}_valid_dates']=int(pivot[m].notna().sum())
            for later,earlier in COMPARISONS:
                delta=pivot[later]-pivot[earlier];result[f'{later}-{earlier}_RankIC_change']=delta.mean()
                result[f'{later}-{earlier}_paired_dates']=int(delta.notna().sum())
            result['status']='insufficient_stocks' if result['max_group_stocks']<MIN_COMMODITY_STOCKS else 'ok'
            summary.append(result)
    return daily,pd.DataFrame(summary)


def importance_summary(importance):
    rows=[]
    for model,g in importance.groupby('model',sort=True):
        for group in ('Traditional','Fundamental','State','Exposure'):
            selected=g[g.group.eq(group)]
            rows.append({'model':model,'group':group,'features':len(selected),'gain':selected.gain.sum(),'gain_share':selected.gain_share.sum()})
    return pd.DataFrame(rows)


def run(source=SOURCE,out=OUTPUT):
    source,out=Path(source),Path(out)
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    source_paths=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths}
    panel,pair,sessions=prepare_panel(source)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.lightgbm_',dir=out.parent) as temp:
        stage=Path(temp)/'data';stage.mkdir()
        predictions,training,history,importance,version=train_models(panel,stage)
        daily=daily_evaluation(predictions,sessions);overall=overall_metrics(daily,training)
        comparisons,comparison_daily=paired_gains(daily,sessions)
        commodity_daily,commodity=commodity_evaluation(pair,predictions,sessions)
        grouped=importance_summary(importance)
        assert len(overall)==6 and len(comparisons)==6 and len(commodity)==16
        assert len(daily)==182*3 and daily.loc[daily.RankIC.notna(),'valid_stocks'].ge(MIN_STOCKS).all()
        assert not predictions.duplicated(KEYS).any() and predictions.prediction_date.lt('2025-01-01').all()
        assert predictions.label_end_date.lt('2025-01-01').all()
        assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths}
        assert overall.groupby('sampling').zero_rank_mse.nunique().eq(1).all()
        np.testing.assert_allclose(grouped.groupby('model').gain_share.sum(),1,atol=1e-12)
        tables={'sample_predictions':predictions,'training_summary':training,'training_history':history,'daily_evaluation':daily,
                'overall_metrics':overall,'paired_comparisons':comparisons,'daily_paired_changes':comparison_daily,
                'commodity_daily_evaluation':commodity_daily,'commodity_evaluation':commodity,'feature_importance':importance,
                'importance_by_group':grouped}
        top=importance.sort_values(['model','gain'],ascending=[True,False]).groupby('model').head(10)
        tables['top10_features']=top
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        config={'version':'exposure_lightgbm_seed42','library_version':version,'parameters':PARAMS,'num_boost_round':MAX_ROUNDS,'early_stopping_rounds':PATIENCE,
                'feature_sets':{m:list(fs) for m,fs in FEATURES.items()},'target':TARGET,'stock_momentum_source':MOMENTUM,
                'source':str(source),'model_files':training[['model','model_path','model_sha256']].to_dict('records'),
                'sample_filter':'49 mapped stocks; active; valid return; safe_split train/validation and end strictly before 2025',
                'ranking':'daily rank(method=average) over filtered 49-stock universe, 2*(rank-1)/(N-1)-1',
                'tie_policy':'strict qcut requires five nonempty bins without splitting ties; tie-neutral quintiles allocate equal fractional weights to tied scores crossing rank boundaries; Top K tie at cutoff gets fractional weight to total K',
                'nonoverlap_dates':[str(d.date()) for d in fixed_dates(sessions,'Validation')],
                'device':'Apple CPU OpenMP, deterministic column-wise histogram; all model hyperparameters equal'}
        (stage/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
        audit={'passed':True,'trained_models':3,'seed':42,'train_samples':int(panel.safe_split.eq('train').sum()),'validation_samples':int(panel.safe_split.eq('validation').sum()),
               'same_sample_keys_all_models':True,'rank_label_recomputed_49':True,'source_metadata_unchanged':True,'2025_labels_loaded':False,'model_reload_predictions_exact':True,'fixed_hyperparameters':True,
               'nonoverlap_dates':len(config['nonoverlap_dates']),'validation_dates':int(daily.prediction_date.nunique()),'features':[len(FEATURES[m]) for m in MODELS]}
        (stage/'experiment_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        stage.rename(out)
    print(overall[['sampling','model','Mean_RankIC','rank_mse','Top5_excess','Top10_excess']].to_string(index=False),flush=True)
    print(comparisons.to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();run(args.source,args.output)

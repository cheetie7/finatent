"""Descriptive 2025 factor failure, distribution and frozen prediction diagnostics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_lightgbm_experiment import (SOURCE, FEATURES, MODELS, COMPARISONS, TARGET, KEYS,
    FACTOR_COLUMNS, FEATURE_COLUMNS, MARKET_FACTORS, EXPOSURE_FACTORS, STOCK_MOM, prepare_panel, top_mean_with_ties, hash_file)
from data.commodity.exposure_lightgbm_test_2025 import (OUTPUT as TEST_OUTPUT, PREVIOUS, load_test, top_slot_weights, evaluate_daily, summarize_daily)
from data.commodity.exposure_single_factor_analysis import (OUTPUT as SINGLE, cross_section, correlation, MIN_STOCKS, MIN_COMMODITY_STOCKS)

OUTPUT=Path('experiments/commodity_v2/exposure_lightgbm_failure_diagnostics_2025')
FACTORS=FEATURES['M3']
GROUPS={'Traditional':tuple(FACTOR_COLUMNS)+(STOCK_MOM,),'Fundamental':tuple(FEATURE_COLUMNS),'State':tuple(MARKET_FACTORS),'Exposure':tuple(EXPOSURE_FACTORS)}
FACTOR_GROUP={f:g for g,fields in GROUPS.items() for f in fields}
PERIODS={'train':'2021-2023','validation':'2024','test':'2025'}


def single_factor(panel):
    rows=[]
    for (split,day),g in panel.groupby(['safe_split','prediction_date'],sort=True):
        for field in FACTORS:
            row,_,_=cross_section(g,field,MIN_STOCKS)
            rows.append({'period':PERIODS[split],'year':day.year,'prediction_date':day,'factor':field,**row})
    daily=pd.DataFrame(rows)
    annual=daily.groupby(['factor','year']).RankIC.mean().unstack().reindex(index=FACTORS,columns=range(2021,2026));annual.columns=annual.columns.astype(str)
    for period in PERIODS.values():
        g=daily[daily.period.eq(period)].groupby('factor').RankIC
        annual[f'{period}_Mean_RankIC']=g.mean()
        annual[f'{period}_valid_dates']=g.count()
    test=daily[daily.period.eq('2025')].groupby('factor').RankIC
    std=test.std(ddof=1);annual['2025_RankICIR']=test.mean()/std.where(std.gt(1e-12));annual['2025_RankIC_positive_rate']=test.apply(lambda x:x.dropna().gt(0).mean())
    annual['2025_RankIC_std']=std
    annual['train_2025_reversal']=annual['2021-2023_Mean_RankIC']*annual['2025_Mean_RankIC']<0
    annual['2024_2025_reversal']=annual['2024_Mean_RankIC']*annual['2025_Mean_RankIC']<0
    annual['group']=annual.index.map(FACTOR_GROUP)
    annual=annual.reset_index(names='factor')
    counts=annual.groupby('group',sort=False).agg(factors=('factor','size'),train_2025_reversal=('train_2025_reversal','sum'),
             val_2025_reversal=('2024_2025_reversal','sum')).reset_index()
    counts['train_2025_reversal_rate']=counts.train_2025_reversal/counts.factors;counts['val_2025_reversal_rate']=counts.val_2025_reversal/counts.factors
    return daily,annual,counts


def check_old_factors(daily):
    old=pd.read_csv(SINGLE/'daily_ic.csv',parse_dates=['prediction_date'],float_precision='round_trip')
    keys=['prediction_date','factor'];cols=keys+['IC','RankIC','valid_stocks','unique_factor_values']
    new=daily[daily.year.lt(2025)&daily.factor.ne(STOCK_MOM)][cols]
    left=old[cols].sort_values(keys).reset_index(drop=True);right=new.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=1e-12,atol=1e-12,check_dtype=False)
    return len(left)


def psi_edges(train):
    finite=train[np.isfinite(train)]
    if not len(finite):return None
    if np.ptp(finite)==0:
        return np.array([finite[0],np.nextafter(finite[0],np.inf)])
    return np.unique(np.quantile(finite,np.arange(.1,1,.1)))


def bin_counts(values,edges):
    valid=np.isfinite(values)
    indexes=np.searchsorted(edges,values[valid],side='right')
    return np.r_[np.bincount(indexes,minlength=len(edges)+1),int((~valid).sum())]


def psi_value(train_counts,current_counts):
    # A half-observation pseudo-count keeps empty bins finite. Include the missing-value bin.
    p=(train_counts+.5)/(train_counts.sum()+.5*len(train_counts));q=(current_counts+.5)/(current_counts.sum()+.5*len(current_counts))
    return float(((q-p)*np.log(q/p)).sum())


def distribution(panel):
    rows=[];bins=[]
    for field in FACTORS:
        train=panel.loc[panel.safe_split.eq('train'),field].to_numpy(float)
        edges=psi_edges(train);finite=train[np.isfinite(train)];assert edges is not None
        train_count=bin_counts(train,edges);low,high=np.quantile(finite,[.01,.99])
        for split,period in PERIODS.items():
            a=panel.loc[panel.safe_split.eq(split),field].to_numpy(float);x=a[np.isfinite(a)];c=bin_counts(a,edges)
            q=np.quantile(x,[.05,.5,.95]) if len(x) else [np.nan]*3
            rows.append({'factor':field,'group':FACTOR_GROUP[field],'period':period,'samples':len(a),'valid_samples':len(x),'mean':x.mean() if len(x) else np.nan,
                        'std':x.std(ddof=1) if len(x)>1 else np.nan,'median':q[1],'p05':q[0],'p95':q[2],'missing_rate':1-len(x)/len(a),
                        'PSI':psi_value(train_count,c),'train_p01':low,'train_p99':high,'outside_train_1_99_rate':float(np.mean((x<low)|(x>high))) if len(x) else np.nan,
                        'numeric_bins':len(edges)+1})
            for i,(tr,cur) in enumerate(zip(train_count,c)):
                bins.append({'factor':field,'period':period,'bin':i,'lower_bound':(-np.inf if i==0 else edges[i-1]) if i<=len(edges) else np.nan,
                             'upper_bound':(edges[i] if i<len(edges) else np.inf) if i<=len(edges) else np.nan,'missing_bin':i==len(edges)+1,
                             'train_count':int(tr),'period_count':int(cur)})
    return pd.DataFrame(rows),pd.DataFrame(bins)


def importance_diagnosis(previous,annual):
    raw=pd.read_csv(previous/'feature_importance.csv').query('iteration==200').copy()
    assert len(raw)==19+24+29
    np.testing.assert_allclose(raw.groupby('model').gain_share.sum(),1,atol=1e-12)
    selected=raw.sort_values(['model','gain'],ascending=[True,False]).groupby('model').head(10).copy()
    selected['importance_rank']=selected.groupby('model').cumcount()+1
    return selected.merge(annual[['factor','2021-2023_Mean_RankIC','2024_Mean_RankIC','2025_Mean_RankIC','train_2025_reversal','2024_2025_reversal']],left_on='feature',right_on='factor',validate='many_to_one')


def previous_and_test_predictions(trainval,test,source,test_root,previous,work):
    config_path=test_root/'frozen_evaluation_config.json';config=json.loads(config_path.read_text())
    assert config['prediction_iteration']==200 and config['feature_sets']=={m:list(f) for m,f in FEATURES.items()}
    assert config['model_config_sha256']==hash_file(previous/'experiment_config.json') and config['validation_200_metrics_sha256']==hash_file(previous/'round_metrics.csv')
    for spec in config['model_files']:assert spec['model_sha256']==hash_file(previous/spec['model_path'])
    val=trainval[trainval.safe_split.eq('validation')].copy();val.to_parquet(work/'val.parquet',index=False)
    subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_test_worker',str(work/'val.parquet'),str(config_path),str(previous),str(work/'val_preds.parquet')],check=True)
    pred24=pd.read_parquet(work/'val_preds.parquet');pred25=pd.read_csv(test_root/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    for predicted,panel in ((pred24,val),(pred25,test)):
        cols=KEYS+['label_end_date','forward_return_60',TARGET,'commodity_count']
        pd.testing.assert_frame_equal(predicted[cols].sort_values(KEYS).reset_index(drop=True),panel[cols].sort_values(KEYS).reset_index(drop=True),check_exact=True,check_dtype=False)
    return pred24,pred25


def rank_columns(predictions,models=MODELS):
    predictions=predictions.copy();n=predictions.groupby('prediction_date').stock_id.transform('size')
    predictions['actual_rank']=2*(predictions.groupby('prediction_date').forward_return_60.rank(method='average')-1)/(n-1)-1
    for m in models:
        predictions[f'{m}_rank']=2*(predictions.groupby('prediction_date')[f'{m}_score'].rank(method='average')-1)/(n-1)-1
        predictions[f'{m}_slots']=0.
        for _,g in predictions.groupby('prediction_date'):predictions.loc[g.index,f'{m}_slots']=top_slot_weights(g[f'{m}_score'])
    predictions['pool_weight']=1/n
    return predictions


def group_configuration(predictions,pair,year,models=MODELS):
    stock=rank_columns(predictions,models)
    relations=pair[KEYS+['commodity_id']].copy();assert not relations.duplicated(KEYS+['commodity_id']).any()
    exclusive=relations.groupby(KEYS).commodity_id.apply(lambda x:'|'.join(sorted(x.tolist()))).rename('group').reset_index()
    assert len(exclusive)==len(stock)
    stock=stock.merge(exclusive,on=KEYS,validate='one_to_one')
    product=stock.merge(relations,on=KEYS,validate='one_to_many').assign(group=lambda x:x.commodity_id,allocation=lambda x:1/x.commodity_count)
    exclusive_stock=stock.assign(allocation=1.)
    rows=[]
    for grouping,frame in [('commodity',product),('exclusive_combo',exclusive_stock)]:
        for (day,group),g in frame.groupby(['prediction_date','group'],sort=True):
            weights=g.allocation.to_numpy(float);share=float(np.sum(g.pool_weight*weights));row={'year':year,'prediction_date':day,'grouping':grouping,'group':group,
                 'stocks':len(g),'pool_share':share,'mean_actual_return':float(np.average(g.forward_return_60,weights=weights)),
                 'mean_actual_rank':float(np.average(g.actual_rank,weights=weights))}
            for m in models:
                row[f'{m}_mean_rank']=float(np.average(g[f'{m}_rank'],weights=weights));row[f'{m}_top5_share']=float(np.sum(g[f'{m}_slots']*weights)/5)
                row[f'{m}_rank_bias']=row[f'{m}_mean_rank']-row['mean_actual_rank']
                # For mutually exclusive groups only, also measure the local re-ranked IC when at least 5 stocks exist.
                if grouping=='exclusive_combo':row[f'{m}_within_RankIC']=cross_section(g,f'{m}_score',MIN_COMMODITY_STOCKS)[0]['RankIC']
            rows.append(row)
    daily=pd.DataFrame(rows)
    for col in ['pool_share',*[f'{m}_top5_share' for m in models]]:
        np.testing.assert_allclose(daily.groupby(['grouping','prediction_date'])[col].sum(),1,atol=1e-12)
    # Missing group dates have zero allocation; return/rank means are conditional on an observed group.
    days=stock.prediction_date.nunique();results=[]
    for (grouping,group),g in daily.groupby(['grouping','group'],sort=True):
        row={'year':year,'grouping':grouping,'group':group,'dates_present':len(g),'mean_stocks_when_present':g.stocks.mean(),
             'pool_share':g.pool_share.sum()/days,'mean_actual_return':g.mean_actual_return.mean(),'mean_actual_rank':g.mean_actual_rank.mean()}
        for m in models:
            row[f'{m}_mean_rank']=g[f'{m}_mean_rank'].mean();row[f'{m}_rank_bias']=g[f'{m}_rank_bias'].mean();row[f'{m}_top5_share']=g[f'{m}_top5_share'].sum()/days
            row[f'{m}_top5_overweight']=row[f'{m}_top5_share']-row['pool_share']
            if grouping=='exclusive_combo':
                row[f'{m}_within_RankIC']=g[f'{m}_within_RankIC'].mean();row[f'{m}_within_valid_dates']=g[f'{m}_within_RankIC'].count()
        results.append(row)
    summary=pd.DataFrame(results)
    return stock,daily,summary


def demean_group(values,groups):
    mean=pd.Series(values).groupby(np.asarray(groups),sort=False).transform('mean').to_numpy(float)
    return mean,values-mean


def rank_decomposition(stock,year,models=MODELS):
    rows=[]
    for day,g in stock.groupby('prediction_date',sort=True):
        y=g.actual_rank.to_numpy(float);yc=y-y.mean();gy,wy=demean_group(yc,g.group)
        for m in models:
            x=g[f'{m}_rank'].to_numpy(float);xc=x-x.mean();gx,wx=demean_group(xc,g.group)
            if g.groupby('group')[f'{m}_rank'].nunique().le(1).all():
                gx=xc;wx=np.zeros_like(xc)
            denom=np.sqrt(np.mean(xc**2)*np.mean(yc**2))
            if denom>0:
                total=float(np.mean(xc*yc)/denom);between=float(np.mean(gx*gy)/denom);within=float(np.mean(wx*wy)/denom)
                np.testing.assert_allclose(between+within,total,atol=1e-12)
                np.testing.assert_allclose(total,correlation(x,y),atol=1e-12)
            else:total=between=within=np.nan
            rows.append({'year':year,'prediction_date':day,'model':m,'total_RankIC':total,'between_RankIC_contribution':between,
                         'within_RankIC_contribution':within,'between_group_correlation':correlation(gx,gy),'within_group_correlation':correlation(wx,wy),
                         'exclusive_groups':g.group.nunique()})
    return pd.DataFrame(rows)


def cross_date_metrics(predictions):
    rows=[]
    for day,g in predictions.groupby('prediction_date',sort=True):
        y=g.forward_return_60.to_numpy(float);pool=y.mean();yr=pd.Series(y).rank(method='average').to_numpy(float)
        for m in MODELS:
            score=g[f'{m}_score'].to_numpy(float);rank=correlation(pd.Series(score).rank(method='average'),yr)
            t5=top_mean_with_ties(score,y,5)[0];t10=top_mean_with_ties(score,y,10)[0]
            rows.append({'prediction_date':day,'model':m,'RankIC':rank,'Top5':t5,'Top10':t10,'Pool':pool,'Top5_excess':t5-pool,'Top10_excess':t10-pool})
    frame=pd.DataFrame(rows)
    return frame.groupby('model',sort=True)[['RankIC','Top5','Top10','Pool','Top5_excess','Top10_excess']].mean().reset_index()


def leave_one_out(predictions):
    baseline=cross_date_metrics(predictions).set_index('model');rows=[]
    for stock_id in sorted(predictions.stock_id.unique()):
        sub=predictions[predictions.stock_id.ne(stock_id)]
        assert sub.prediction_date.nunique()==predictions.prediction_date.nunique()
        result=cross_date_metrics(sub)
        for r in result.itertuples(index=False):
            row={'removed_stock':stock_id,'model':r.model,'samples':len(sub)}
            for f in ['RankIC','Top5','Top10','Pool','Top5_excess','Top10_excess']:
                row[f]=getattr(r,f);row[f'{f}_change']=getattr(r,f)-baseline.loc[r.model,f]
            rows.append(row)
    table=pd.DataFrame(rows);assert len(table)==49*3
    comparisons=[]
    for stock,g in table.groupby('removed_stock',sort=True):
        g=g.set_index('model')
        for ref in ('M1','M2'):
            comparisons.append({'removed_stock':stock,'comparison':f'M3-{ref}',**{f'{m}_change':g.loc['M3',m]-g.loc[ref,m] for m in ['RankIC','Top5_excess','Top10_excess']}})
    comparison=pd.DataFrame(comparisons);counts=[]
    for name,g in comparison.groupby('comparison',sort=False):
        row={'comparison':name,'leave_one_out_cases':len(g)}
        for metric in ('RankIC','Top5_excess','Top10_excess'):
            v=g[f'{metric}_change'];row[f'{metric}_wins']=int(v.gt(1e-12).sum());row[f'{metric}_ties']=int(v.abs().le(1e-12).sum())
        counts.append(row)
    return baseline.reset_index(),table,comparison,pd.DataFrame(counts)


def run(source=SOURCE,previous=PREVIOUS,test_root=TEST_OUTPUT,out=OUTPUT):
    source,previous,test_root,out=map(Path,(source,previous,test_root,out))
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    protected=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json',previous/'experiment_config.json',previous/'round_metrics.csv',
               previous/'feature_importance.csv',*[previous/f'{m}_200.txt' for m in MODELS],test_root/'sample_predictions.csv',test_root/'frozen_evaluation_config.json']
    before={str(p):hash_file(p) for p in protected}
    historical,pair_history,_=prepare_panel(source);test,pair_test,sessions,anchors=load_test(source)
    panel=pd.concat([historical,test],ignore_index=True)
    assert len(panel)==49442 and not panel.duplicated(KEYS).any() and len(FACTORS)==29
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.factor_failure_',dir=out.parent) as temp:
        work=Path(temp);stage=work/'results';stage.mkdir()
        daily,annual,reversals=single_factor(panel);old_matched=check_old_factors(daily)
        quality,bins=distribution(panel);importance=importance_diagnosis(previous,annual)
        print('29-factor annual stability and PSI complete.',flush=True)
        pred24,pred25=previous_and_test_predictions(historical,test,source,test_root,previous,work)
        base24=cross_date_metrics(pred24).set_index('model');old24=pd.read_csv(previous/'round_metrics.csv').query('iteration==200').set_index('model')
        np.testing.assert_allclose(base24.RankIC,old24.Mean_RankIC,atol=1e-12)
        np.testing.assert_allclose(base24[['Top5_excess','Top10_excess']],old24[['Top5_excess','Top10_excess']],atol=1e-12)
        # 2025 uses saved predictions. Check the repeated evaluation against the previous frozen report.
        base25=cross_date_metrics(pred25).set_index('model');old25=pd.read_csv(test_root/'overall_metrics.csv').query("sampling=='overlapping'").set_index('model')
        np.testing.assert_allclose(base25.RankIC,old25.Mean_RankIC,atol=1e-12)
        np.testing.assert_allclose(base25[['Top5_excess','Top10_excess']],old25[['Top5_excess','Top10_excess']],atol=1e-12)
        stock24,conf24,sum24=group_configuration(pred24,pair_history[pair_history.safe_split.eq('validation')],2024)
        stock25,conf25,sum25=group_configuration(pred25,pair_test,2025)
        group_daily=pd.concat([conf24,conf25],ignore_index=True);group_summary=pd.concat([sum24,sum25],ignore_index=True)
        decomp=pd.concat([rank_decomposition(stock24,2024),rank_decomposition(stock25,2025)],ignore_index=True)
        decomp_summary=decomp.groupby(['year','model'],sort=True).mean(numeric_only=True).reset_index()
        print('Group allocations and exact rank covariance decomposition complete.',flush=True)
        baseline,loo,loo_comparisons,loo_counts=leave_one_out(pred25)
        print('49 leave-one-stock-out evaluations complete.',flush=True)
        assert before=={str(p):hash_file(p) for p in protected}
        top_drift=quality[quality.period.eq('2025')].sort_values('PSI',ascending=False).head(10)
        tables={'daily_single_factor':daily,'annual_factor_rankic':annual,'direction_reversal_by_group':reversals,'top10_gain_factor_diagnosis':importance,
                'factor_distribution':quality,'psi_bin_counts':bins,'top10_2025_psi':top_drift,'group_configuration_daily':group_daily,'group_configuration_summary':group_summary,
                'rank_decomposition_daily':decomp,'rank_decomposition_summary':decomp_summary,'leave_one_out':loo,'leave_one_out_comparisons':loo_comparisons,
                'leave_one_out_win_counts':loo_counts,'original_2025_metrics':baseline,'validation_2024_predictions':pred24}
        for name,frame in tables.items():frame.to_csv(stage/f'{name}.csv',index=False)
        audit={'passed':True,'train_samples':31720,'validation_samples':8871,'test_samples':8851,'factors':29,'old_daily_ic_rows_matched':old_matched,
               '2024_frozen_predictions_recomputed_and_metrics_matched':True,'2025_saved_predictions_reused_and_metrics_matched':True,'no_model_training':True,
               'source_and_frozen_artifacts_hashes_unchanged':True,'leave_one_out_stocks':49,'rank_decomposition_adds_exactly':True,
               'commodity_allocation_weights_sum_to_one':True,'psi_bins':'training decile cut points, deduplicated; missing bin; symmetric 0.5 pseudo-count; outside interval computed on finite values',
               'exploratory_post_holdout':True}
        (stage/'diagnostic_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n');stage.rename(out)
    print(reversals.to_string(index=False),flush=True);print(decomp_summary.to_string(index=False),flush=True);print(loo_counts.to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--previous',type=Path,default=PREVIOUS);parser.add_argument('--test-root',type=Path,default=TEST_OUTPUT);parser.add_argument('--output',type=Path,default=OUTPUT)
    a=parser.parse_args();run(a.source,a.previous,a.test_root,a.output)

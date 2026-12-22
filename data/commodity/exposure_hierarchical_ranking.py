"""Lexicographic group/stock rankings from frozen five-model predictions only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_factors import OUTPUT as SOURCE, hash_file
from data.commodity.exposure_commodity_only_ablation import OUTPUT as PREVIOUS, MODELS as ORIGINAL_MODELS
from data.commodity.exposure_lightgbm_experiment import KEYS, TARGET, rank_targets, top_mean_with_ties
from data.commodity.exposure_lightgbm_test_2025 import top_slot_weights, aggregate_attribution
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from data.commodity.exposure_single_factor_analysis import cross_section, MIN_STOCKS

OUTPUT=Path('experiments/commodity_v2/exposure_hierarchical_ranking')
SECONDARY={'M6':'M1','M7':'M3'}
MODELS=ORIGINAL_MODELS+tuple(SECONDARY)
COMPARISONS=(('M6','M4'),('M7','M4'),('M6','M1'),('M7','M3'),('M7','M6'))


def lexicographic_rank(primary,secondary):
    """Ascending rank values (highest priority gets largest score); exact double ties get average rank."""
    primary=np.asarray(primary,float);secondary=np.asarray(secondary,float);n=len(primary)
    assert primary.shape==secondary.shape and n>=2 and np.isfinite(primary).all() and np.isfinite(secondary).all()
    order=np.lexsort((secondary,primary))
    a,b=primary[order],secondary[order]
    starts=np.r_[0,np.flatnonzero((a[1:]!=a[:-1])|(b[1:]!=b[:-1]))+1]
    ends=np.r_[starts[1:],n]
    ranks=np.empty(n,float);ranks[order]=np.repeat((starts+1+ends)/2,ends-starts)
    return 2*(ranks-1)/(n-1)-1


def load_frozen(source,previous):
    pred=pd.read_csv(previous/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    assert len(pred)==17722 and pred.stock_id.nunique()==49 and not pred.duplicated(KEYS).any()
    assert pred.groupby(pred.prediction_date.dt.year).size().to_dict()=={2024:8871,2025:8851}
    assert pred.prediction_date.dt.year.eq(pred.label_end_date.dt.year).all()
    np.testing.assert_allclose(pred[TARGET],rank_targets(pred),rtol=0,atol=1e-15)
    assert np.isfinite(pred[[f'{m}_score' for m in ORIGINAL_MODELS]].to_numpy(float)).all()
    pairs=pd.read_parquet(source/'stock_commodity_factors.parquet',columns=KEYS+['commodity_id'],
                         filters=[('prediction_date','>=',pd.Timestamp('2024-01-01')),('prediction_date','<',pd.Timestamp('2026-01-01'))])
    pairs=pairs.merge(pred[KEYS+['commodity_count']],on=KEYS,validate='many_to_one')
    assert not pairs.duplicated(KEYS+['commodity_id']).any()
    assert pairs.groupby(KEYS).size().eq(pairs.groupby(KEYS).commodity_count.first()).all()
    combos=pairs.groupby(KEYS).commodity_id.apply(lambda x:'|'.join(sorted(x.tolist()))).rename('group').reset_index()
    assert combos.group.nunique()==11 and len(combos)==len(pred)
    combined=pred.merge(combos,on=KEYS,validate='one_to_one')
    pd.testing.assert_frame_equal(combined[pred.columns],pred,check_exact=True)
    old=pd.read_csv(previous/'daily_evaluation.csv',parse_dates=['prediction_date'])
    anchors={year:pd.DatetimeIndex(old.loc[old.year.eq(year)&old.model.eq('M1')&old.nonoverlap,'prediction_date']) for year in (2024,2025)}
    assert all(len(ds)==4 for ds in anchors.values())
    return combined,pairs,anchors


def build_rankings(predictions):
    result=predictions.copy();rows=[]
    for day,g in result.groupby('prediction_date',sort=True):
        combos=g.groupby('group').M4_score.agg(['first','nunique','size'])
        assert combos['nunique'].eq(1).all()
        counts=combos['first'].value_counts();tied=counts[counts.gt(1)]
        tied_groups=int(tied.sum());tied_pairs=int((tied*(tied-1)/2).sum())
        groups=len(combos);all_pairs=groups*(groups-1)//2
        row={'prediction_date':day,'year':day.year,'groups':groups,'unique_group_M4_scores':len(counts),
             'cross_group_tie':bool(tied_groups),'tied_groups':tied_groups,'group_pairs':all_pairs,'tied_group_pairs':tied_pairs,
             'tied_group_fraction':tied_groups/groups,'tied_group_pair_fraction':tied_pairs/all_pairs if all_pairs else np.nan,
             'stock_fraction_in_tied_groups':float(combos.loc[combos['first'].isin(tied.index),'size'].sum()/len(g))}
        for model,secondary in SECONDARY.items():
            rank=lexicographic_rank(g.M4_score,g[f'{secondary}_score']);result.loc[g.index,f'{model}_score']=rank
            bounds=pd.DataFrame({'primary':g.M4_score.to_numpy(float),'rank':rank}).groupby('primary')['rank'].agg(['min','max'])
            violations=int((bounds['min'].to_numpy()[1:]<=bounds['max'].to_numpy()[:-1]).sum())
            assert violations==0
            row[f'{model}_strict_group_order_violations']=violations
            # Each group with a tied primary retains secondary priority, including across the group boundary.
            row[f'{model}_exact_double_tied_stocks']=int(pd.DataFrame({'a':g.M4_score,'b':g[f'{secondary}_score']}).duplicated(['a','b'],keep=False).sum())
        rows.append(row)
    pd.testing.assert_frame_equal(result[predictions.columns],predictions,check_exact=True)
    return result,pd.DataFrame(rows)


def evaluate(predictions,anchors):
    daily=[];contributions=[]
    for day,g in predictions.groupby('prediction_date',sort=True):
        year=day.year;returns=g.forward_return_60.to_numpy(float);n=len(g);pool=float(returns.mean())
        assert n>=MIN_STOCKS
        for model in MODELS:
            field=f'{model}_score';score=g[field].to_numpy(float)
            rank=cross_section(g,field,MIN_STOCKS)[0]['RankIC']
            slots=top_slot_weights(score);top5=top_mean_with_ties(score,returns,5)[0];top10=top_mean_with_ties(score,returns,10)[0]
            np.testing.assert_allclose(slots@returns/5,top5,atol=1e-12)
            selected=slots>0
            groups=g.loc[selected,'group'].nunique()
            daily.append({'year':year,'prediction_date':day,'model':model,'nonoverlap':day in anchors[year],'pool_stocks':n,
                          'RankIC':rank,'Top5':top5,'Top10':top10,'Pool':pool,'Top5_excess':top5-pool,'Top10_excess':top10-pool,
                          'Top5_nonzero_stocks':int(selected.sum()),'Top5_exclusive_groups':groups,'Top5_single_exclusive_group':groups==1})
            if model in SECONDARY:
                contribution=slots/5*(returns-pool);np.testing.assert_allclose(contribution.sum(),top5-pool,atol=1e-12)
                frame=g[KEYS+['group','commodity_count','forward_return_60']].copy();frame['model']=model;frame['year']=year
                frame['top5_effective_slots']=slots;frame['top5_weight']=slots/5;frame['pool_return']=pool;frame['daily_top5_contribution']=contribution
                contributions.append(frame)
    return pd.DataFrame(daily),pd.concat(contributions,ignore_index=True)


def summary(daily):
    rows=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for (year,model),g in frame.groupby(['year','model'],sort=True):
            rank=g.RankIC.dropna();std=rank.std(ddof=1);mean=rank.mean()
            rows.append({'year':year,'sampling':sampling,'model':model,'samples':int(g.pool_stocks.sum()),'prediction_dates':len(g),'valid_rankic_dates':len(rank),
                         'Mean_RankIC':mean,'RankICIR':mean/std if pd.notna(std) and std>1e-12 else np.nan,'RankIC_positive_rate':rank.gt(0).mean(),
                         **{c:g[c].mean() for c in ('Top5','Top10','Pool','Top5_excess','Top10_excess')},
                         'Top5_win_rate':g.Top5_excess.gt(0).mean(),'Top10_win_rate':g.Top10_excess.gt(0).mean(),
                         'mean_top5_nonzero_stocks':g.Top5_nonzero_stocks.mean(),'mean_top5_exclusive_groups':g.Top5_exclusive_groups.mean(),
                         'single_group_top5_rate':g.Top5_single_exclusive_group.mean()})
    return pd.DataFrame(rows)


def comparisons(daily):
    rows=[];details=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for year,g in frame.groupby('year',sort=True):
            for later,earlier in COMPARISONS:
                a=g[g.model.eq(earlier)].set_index('prediction_date');b=g[g.model.eq(later)].set_index('prediction_date')
                assert a.index.equals(b.index) and a.pool_stocks.equals(b.pool_stocks)
                delta=b[['RankIC','Top5_excess','Top10_excess']]-a[['RankIC','Top5_excess','Top10_excess']]
                row={'year':year,'sampling':sampling,'comparison':f'{later}-{earlier}'}
                for field in delta.columns:
                    values=delta[field].dropna();row[f'{field}_change']=values.mean();row[f'{field}_improvement_rate']=values.gt(0).mean();row[f'{field}_improved_dates']=int(values.gt(0).sum());row[f'{field}_paired_dates']=len(values)
                rows.append(row)
                if sampling=='overlapping':details.append(delta.reset_index().assign(year=year,comparison=f'{later}-{earlier}',nonoverlap=a.nonoverlap.to_numpy()))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def diagnose_concentration(attr,pairs,daily,summary_table):
    stocks=[];products=[];exclusive=[];concentration=[]
    for year,g in attr.groupby('year',sort=True):
        days=g.prediction_date.nunique();s,p=aggregate_attribution(g,pairs[pairs.prediction_date.dt.year.eq(year)],days)
        stocks.append(s.assign(year=year));products.append(p.assign(year=year))
        x=g.groupby(['model','group'],sort=True).agg(effective_top5_slots=('top5_effective_slots','sum'),contribution_sum=('daily_top5_contribution','sum')).reset_index()
        x['top5_slot_share']=x.effective_top5_slots/(5*days);x['mean_daily_contribution']=x.contribution_sum/days;exclusive.append(x.assign(year=year))
        reference=summary_table[summary_table.year.eq(year)&summary_table.sampling.eq('overlapping')&summary_table.model.isin(SECONDARY)].set_index('model')
        for tab in (s,p,x):
            np.testing.assert_allclose(tab.groupby('model').mean_daily_contribution.sum(),reference.Top5_excess,atol=1e-12)
            np.testing.assert_allclose(tab.groupby('model').top5_slot_share.sum(),1,atol=1e-12)
        for model,sg in s.groupby('model',sort=True):
            positive=sg.mean_daily_contribution.clip(lower=0);gross=positive.sum();leading=sg.loc[positive.idxmax()]
            pg=p[p.model.eq(model)];xg=x[x.model.eq(model)]
            dd=daily[daily.year.eq(year)&daily.model.eq(model)]
            concentration.append({'year':year,'model':model,'mean_top5_exclusive_groups':dd.Top5_exclusive_groups.mean(),'single_group_top5_rate':dd.Top5_single_exclusive_group.mean(),
                                  'single_group_top5_dates':int(dd.Top5_single_exclusive_group.sum()),'top5_stocks_slot_share':sg.top5_slot_share.nlargest(5).sum(),
                                  'largest_commodity_group':pg.loc[pg.top5_slot_share.idxmax(),'commodity_id'],'largest_commodity_share':pg.top5_slot_share.max(),
                                  'largest_exclusive_group':xg.loc[xg.top5_slot_share.idxmax(),'group'],'largest_exclusive_share':xg.top5_slot_share.max(),
                                  'largest_positive_stock':leading.stock_id,'largest_positive_contribution':float(positive.max()),'gross_positive_contribution':gross,
                                  'largest_stock_positive_share':float(positive.max()/gross) if gross>0 else np.nan,'net_top5_excess':sg.mean_daily_contribution.sum()})
    return pd.concat(stocks,ignore_index=True),pd.concat(products,ignore_index=True),pd.concat(exclusive,ignore_index=True),pd.DataFrame(concentration)


def run(source=SOURCE,previous=PREVIOUS,out=OUTPUT):
    source,previous,out=map(Path,(source,previous,out))
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    paths=[previous/'sample_predictions.csv',previous/'daily_evaluation.csv',previous/'overall_metrics.csv',previous/'rank_decomposition_summary.csv',source/'stock_commodity_factors.parquet']
    before={str(p):hash_file(p) for p in paths}
    predictions,pairs,anchors=load_frozen(source,previous)
    ranked,tie_days=build_rankings(predictions)
    daily,attr=evaluate(ranked,anchors);metrics=summary(daily);comparison,pair_daily=comparisons(daily)
    prior=pd.read_csv(previous/'overall_metrics.csv').set_index(['year','sampling','model']).sort_index()
    reproduced=metrics[metrics.model.isin(ORIGINAL_MODELS)].set_index(['year','sampling','model']).sort_index()
    for col in ('Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10','Pool','Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate','mean_top5_nonzero_stocks'):
        np.testing.assert_allclose(reproduced[col],prior[col],rtol=1e-10,atol=1e-12,equal_nan=True)
    decompositions=[]
    for year,g in ranked.groupby(ranked.prediction_date.dt.year,sort=True):
        parts=rank_columns(g,models=('M4','M6','M7'));decompositions.append(rank_decomposition(parts,year,models=('M4','M6','M7')))
    decomp=pd.concat(decompositions,ignore_index=True);ds=decomp.groupby(['year','model'],sort=True).agg(total_RankIC=('total_RankIC','mean'),between_RankIC_contribution=('between_RankIC_contribution','mean'),
            within_RankIC_contribution=('within_RankIC_contribution','mean'),between_group_correlation=('between_group_correlation','mean'),within_group_correlation=('within_group_correlation','mean'),valid_RankIC_dates=('total_RankIC','count')).reset_index()
    np.testing.assert_allclose(ds.total_RankIC,ds.between_RankIC_contribution+ds.within_RankIC_contribution,atol=1e-12)
    old_m4=pd.read_csv(previous/'rank_decomposition_summary.csv').query("model=='M4'").set_index('year');new_m4=ds.query("model=='M4'").set_index('year')
    for col in ('total_RankIC','between_RankIC_contribution','within_RankIC_contribution','between_group_correlation','within_group_correlation'):
        np.testing.assert_allclose(old_m4[col],new_m4[col],atol=1e-12,equal_nan=True)
    stock,commodity,exclusive,conc=diagnose_concentration(attr,pairs,daily,metrics)
    tie_summary=tie_days.groupby('year',sort=True).agg(prediction_dates=('prediction_date','size'),dates_with_cross_group_ties=('cross_group_tie','sum'),
            cross_group_tie_rate=('cross_group_tie','mean'),mean_tied_group_fraction=('tied_group_fraction','mean'),mean_tied_group_pair_fraction=('tied_group_pair_fraction','mean'),
            mean_stock_fraction_in_tied_groups=('stock_fraction_in_tied_groups','mean'),total_group_pairs=('group_pairs','sum'),total_tied_group_pairs=('tied_group_pairs','sum'),
            M6_order_violations=('M6_strict_group_order_violations','sum'),M7_order_violations=('M7_strict_group_order_violations','sum')).reset_index()
    assert before=={str(p):hash_file(p) for p in paths}
    assert len(daily)==(182+183)*7 and len(metrics)==28 and len(comparison)==20
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.hierarchical_',dir=out.parent) as temp:
        stage=Path(temp)/'data';stage.mkdir()
        tables={'ranked_predictions':ranked,'daily_evaluation':daily,'overall_metrics':metrics,'paired_comparisons':comparison,'daily_paired_changes':pair_daily,
                'rank_decomposition_daily':decomp,'rank_decomposition_summary':ds,'group_tie_daily':tie_days,'group_tie_summary':tie_summary,
                'daily_top5_contributions':attr,'stock_top5_contributions':stock,'commodity_top5_contributions':commodity,'exclusive_group_top5_contributions':exclusive,
                'concentration_summary':conc}
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        audit={'passed':True,'no_model_training':True,'existing_predictions_unchanged':True,'existing_five_model_metrics_reproduced':True,'M4_decomposition_reproduced':True,
               'stock_count':49,'validation_2024_samples':8871,'evaluation_2025_samples':8851,'exclusive_mapping_combinations':11,'strict_group_order_violations':0,
               'all_contributions_reconciled':True,'prior_input_sha256':before,'nonoverlap_dates':{str(y):[str(d.date()) for d in dates] for y,dates in anchors.items()},
               'ranking_rule':'M4 descending primary; M1 or M3 descending secondary; exact double ties average rank and fractional TopK allocation; no score changes or blend',
               'exploratory_post_holdout':True}
        (stage/'experiment_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n');stage.rename(out)
    print(metrics[['year','sampling','model','Mean_RankIC','Top5_excess','Top10_excess','mean_top5_nonzero_stocks','single_group_top5_rate']].to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--previous',type=Path,default=PREVIOUS);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();run(args.source,args.previous,args.output)

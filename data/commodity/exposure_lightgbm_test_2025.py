"""Frozen 200-tree cross-year evaluation of the three LightGBM ablations."""
import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_factors import (OUTPUT as SOURCE, CALENDAR, ALL_FACTORS,
    FEATURE_COLUMNS, hash_file)
from data.commodity.exposure_lightgbm_experiment import (FEATURES, MODELS, COMPARISONS, TARGET,
    KEYS, STOCK_MOM, MOMENTUM, rank_targets, top_mean_with_ties, tie_neutral_quintiles)
from data.commodity.exposure_lightgbm_rounds import OUTPUT as PREVIOUS
from data.commodity.exposure_single_factor_analysis import cross_section, quintiles, nw_hac, GROUPS, MIN_STOCKS, MIN_COMMODITY_STOCKS

OUTPUT=Path('experiments/commodity_v2/exposure_lightgbm_frozen_2025')
METRICS=['Mean_RankIC','RankICIR','Top5_excess','Top10_excess']


def freeze(previous,source,path):
    config_path=previous/'experiment_config.json';config=json.loads(config_path.read_text())
    assert config['num_boost_round']==200 and config['early_stopping_rounds'] is None
    assert config['feature_sets']=={m:list(fs) for m,fs in FEATURES.items()}
    assert config['target']==TARGET and config['parameters']['seed']==42
    assert [x['model'] for x in config['model_files']]==list(MODELS)
    for spec in config['model_files']:
        assert spec['num_trees']==200 and hash_file(previous/spec['model_path'])==spec['model_sha256']
    frozen=config|{'prediction_iteration':200,'model_source':str(previous),'model_config_sha256':hash_file(config_path),
                  'validation_200_metrics_sha256':hash_file(previous/'round_metrics.csv'),'source':str(source),
                  'source_manifest_sha256':hash_file(source/'manifest.json'),'test_year':2025,'model_selection_allowed':False,
                  'training_allowed':False,'cross_year_exploratory':True}
    path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
    return frozen


def load_test(source):
    filters=[('safe_split','=','test'),('stock_active','=',True),('commodity_count','>',0),
             ('prediction_date','>=',pd.Timestamp('2025-01-01')),('prediction_date','<',pd.Timestamp('2026-01-01')),
             ('label_end_date','<',pd.Timestamp('2026-01-01'))]
    pit_dates=[f'{f}_{suffix}' for f in FEATURE_COLUMNS for suffix in ('available_from','announcement_date')]
    columns=KEYS+['safe_split','stock_active','commodity_count','label_end_date','forward_return_60','fundamental_report_period']+list(ALL_FACTORS)+pit_dates
    panel=pd.read_parquet(source/'stock_factors.parquet',columns=columns,filters=filters)
    assert not panel.duplicated(KEYS).any() and panel.stock_id.nunique()==49
    assert panel.stock_active.all() and panel.safe_split.eq('test').all() and np.isfinite(panel.forward_return_60).all()
    assert panel.prediction_date.between('2025-01-01','2025-12-31').all() and panel.label_end_date.between('2025-01-01','2025-12-31').all()
    assert (panel.fundamental_report_period.isna()|panel.fundamental_report_period.le(panel.prediction_date)).all()
    for field in FEATURE_COLUMNS:
        valid=panel[field].notna();available=panel[f'{field}_available_from'];announced=panel[f'{field}_announcement_date']
        assert available[valid].notna().all() and announced[valid].notna().all()
        assert (available[valid]<=panel.prediction_date[valid]).all() and (announced[valid]<panel.prediction_date[valid]).all()
    pair_columns=KEYS+['commodity_id',MOMENTUM,'commodity_source_date','state_known_date','pair_window_end_date']
    pair=pd.read_parquet(source/'stock_commodity_factors.parquet',columns=pair_columns,
                        filters=[('prediction_date','>=',pd.Timestamp('2025-01-01')),('prediction_date','<',pd.Timestamp('2026-01-01'))])
    pair=pair.merge(panel[KEYS+['commodity_count']],on=KEYS,validate='many_to_one')
    assert not pair.duplicated(KEYS+['commodity_id']).any() and pair.commodity_id.nunique()==8
    assert pair.groupby(KEYS).size().eq(pair.groupby(KEYS).commodity_count.first()).all()
    for field in ('commodity_source_date','state_known_date','pair_window_end_date'):
        assert pair[field].lt(pair.prediction_date).all()
    diagnostic=pair[KEYS+[MOMENTUM]].drop_duplicates();assert not diagnostic.duplicated(KEYS).any()
    panel=panel.merge(diagnostic,on=KEYS,validate='one_to_one').rename(columns={MOMENTUM:STOCK_MOM})
    assert len(panel)==len(diagnostic) and not np.isinf(panel[list(FEATURES['M3'])].to_numpy(float)).any()
    panel=panel.sort_values(KEYS).reset_index(drop=True);panel[TARGET]=rank_targets(panel)
    assert panel[TARGET].between(-1,1).all() and np.allclose(panel.groupby('prediction_date')[TARGET].mean(),0,atol=1e-12)
    cal=pd.read_parquet(CALENDAR,columns=['trade_date','is_open'],filters=[('trade_date','>=',date(2025,1,1)),('trade_date','<',date(2026,1,1))])
    sessions=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open,'trade_date']).sort_values().unique()).as_unit('ns')
    assert ((sessions.get_indexer(panel.label_end_date)-sessions.get_indexer(panel.prediction_date))==60).all()
    anchors=sessions[:len(sessions)-60:60]
    assert set(anchors)<=set(panel.prediction_date) and np.all(np.diff(sessions.get_indexer(anchors))==60)
    return panel,pair,sessions,anchors


def top_slot_weights(score,k=5):
    """Effective selected-stock count, distributing boundary ties equally."""
    score=np.asarray(score,float);assert np.isfinite(score).all() and 0<k<=len(score)
    kth=np.partition(score,-k)[-k];above=score>kth;ties=score==kth
    slots=k-int(above.sum());weights=np.where(above,1.,np.where(ties,slots/ties.sum(),0.))
    assert np.isclose(weights.sum(),k) and np.min(weights)>=0 and np.max(weights)<=1
    return weights


def evaluate_daily(predictions,anchors,models=MODELS):
    daily=[];attribution=[]
    for day,g in predictions.groupby('prediction_date',sort=True):
        n=len(g);assert n>=MIN_STOCKS
        y=g[TARGET].to_numpy(float);returns=g.forward_return_60.to_numpy(float);pool=returns.mean()
        for model in models:
            field=f'{model}_score';score=g[field].to_numpy(float)
            row,_,_=cross_section(g,field,MIN_STOCKS)
            top5,_,_=top_mean_with_ties(score,returns,5);top10,_,_=top_mean_with_ties(score,returns,10)
            slots=top_slot_weights(score);contribution=slots/5*(returns-pool)
            np.testing.assert_allclose(np.dot(slots,returns)/5,top5,rtol=0,atol=1e-12)
            np.testing.assert_allclose(contribution.sum(),top5-pool,rtol=0,atol=1e-12)
            daily.append({'prediction_date':day,'model':model,'nonoverlap':day in anchors,'pool_stocks':n,**row,
                          'rank_mse':float(np.mean((score-y)**2)),'zero_rank_mse':float(np.mean(y**2)),
                          'Top5':top5,'Top10':top10,'Pool':pool,'Top5_excess':top5-pool,'Top10_excess':top10-pool,
                          **quintiles(score,returns,MIN_STOCKS),**tie_neutral_quintiles(score,returns)})
            attr=g[KEYS+['commodity_count','forward_return_60']].copy();attr['model']=model
            attr['top5_effective_slots']=slots;attr['top5_weight']=slots/5;attr['pool_return']=pool;attr['daily_top5_contribution']=contribution
            attribution.append(attr)
    return pd.DataFrame(daily),pd.concat(attribution,ignore_index=True)


def summarize_daily(daily):
    rows=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for model,g in frame.groupby('model',sort=True):
            rank=g.RankIC.dropna();std=rank.std(ddof=1);mean=rank.mean();valid=g[g.RankIC.notna()];groups=g[g.group_status.eq('ok')]
            row={'sampling':sampling,'model':model,'samples':int(g.pool_stocks.sum()),'prediction_dates':len(g),'valid_rankic_dates':len(rank),
                 'mean_stocks':g.pool_stocks.mean(),'Mean_IC':valid.IC.mean(),'Mean_RankIC':mean,'RankICIR':mean/std if pd.notna(std) and std>1e-12 else np.nan,
                 'RankIC_positive_rate':rank.gt(0).mean(),'rank_mse':float(np.average(g.rank_mse,weights=g.pool_stocks)),'zero_rank_mse':float(np.average(g.zero_rank_mse,weights=g.pool_stocks)),
                 'Top5_win_rate':g.Top5_excess.gt(0).mean(),'Top10_win_rate':g.Top10_excess.gt(0).mean(),'strict_quintile_dates':len(groups)}
            row.update({k:g[k].mean() for k in ['Top5','Top10','Pool','Top5_excess','Top10_excess',*[f'tie_neutral_{q}' for q in GROUPS+['Q5_minus_Q1']]]})
            row.update({f'strict_{q}':groups[q].mean() for q in GROUPS+['Q5_minus_Q1']})
            rows.append(row)
    return pd.DataFrame(rows)


def compare_daily(daily,summary,sessions):
    rows=[];details=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        stat=summary[summary.sampling.eq(sampling)].set_index('model')
        for later,earlier in COMPARISONS:
            left=frame[frame.model.eq(earlier)].set_index('prediction_date');right=frame[frame.model.eq(later)].set_index('prediction_date')
            assert left.index.equals(right.index) and left.pool_stocks.equals(right.pool_stocks)
            delta=right[['RankIC','Top5_excess','Top10_excess']]-left[['RankIC','Top5_excess','Top10_excess']]
            rank=delta.RankIC.dropna();top=delta.Top5_excess;comparison=f'{later}-{earlier}'
            row={'sampling':sampling,'comparison':comparison,'RankIC_change':rank.mean(),'RankICIR_change':stat.loc[later,'RankICIR']-stat.loc[earlier,'RankICIR'],
                 'Top5_excess_change':top.mean(),'Top10_excess_change':delta.Top10_excess.mean(),'paired_rankic_dates':len(rank),'daily_rankic_improvement_rate':rank.gt(0).mean(),
                 'paired_top5_dates':len(top),'daily_top5_improvement_rate':top.gt(0).mean(),'rankic_improved_dates':int(rank.gt(0).sum()),'top5_improved_dates':int(top.gt(0).sum())}
            if sampling=='overlapping':
                row.update({f'RankIC_{k}':v for k,v in nw_hac(delta.RankIC,delta.index,sessions).items()})
                row.update({f'Top5_{k}':v for k,v in nw_hac(delta.Top5_excess,delta.index,sessions).items()})
                details.append(delta.reset_index().assign(comparison=comparison,nonoverlap=left.nonoverlap.to_numpy()))
            rows.append(row)
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def commodity_evaluation(pair,predictions,models=MODELS,comparisons=COMPARISONS):
    joined=pair[KEYS+['commodity_id']].merge(predictions,on=KEYS,validate='many_to_one')
    assert not joined.duplicated(KEYS+['commodity_id']).any()
    dates=predictions.prediction_date.sort_values().unique();rows=[]
    for c,own in joined.groupby('commodity_id',sort=True):
        by_date={day:g for day,g in own.groupby('prediction_date')};empty=own.iloc[:0]
        for day in dates:
            g=by_date.get(day,empty)
            for model in models:
                row,_,_=cross_section(g,f'{model}_score',MIN_COMMODITY_STOCKS)
                rows.append({'commodity':c,'prediction_date':day,'model':model,**row})
    daily=pd.DataFrame(rows);results=[]
    for c,g in daily.groupby('commodity',sort=True):
        pivot=g.pivot(index='prediction_date',columns='model',values='RankIC')
        row={'commodity':c,'max_group_stocks':int(g.valid_stocks.max())}
        for m in models:
            row[f'{m}_RankIC']=pivot[m].mean();row[f'{m}_valid_dates']=int(pivot[m].notna().sum())
        for later,earlier in comparisons:
            delta=pivot[later]-pivot[earlier];row[f'{later}-{earlier}_RankIC_change']=delta.mean();row[f'{later}-{earlier}_paired_dates']=int(delta.notna().sum())
        row['status']='insufficient_stocks' if row['max_group_stocks']<MIN_COMMODITY_STOCKS else 'ok'
        results.append(row)
    return daily,pd.DataFrame(results)


def aggregate_attribution(attribution,pair,dates):
    assert not attribution.duplicated(KEYS+['model']).any()
    stock=attribution.assign(selected=attribution.top5_effective_slots.gt(0)).groupby(['model','stock_id'],sort=True).agg(
        eligible_dates=('prediction_date','size'),selected_dates=('selected','sum'),effective_top5_slots=('top5_effective_slots','sum'),
        contribution_sum=('daily_top5_contribution','sum')).reset_index()
    stock['effective_selection_frequency']=stock.effective_top5_slots/stock.eligible_dates
    stock['top5_slot_share']=stock.effective_top5_slots/(5*dates)
    stock['mean_daily_contribution']=stock.contribution_sum/dates
    # One stock/date value is allocated equally over every associated commodity, without double counting.
    expanded=attribution.merge(pair[KEYS+['commodity_id']],on=KEYS,validate='many_to_many')
    assert not expanded.duplicated(KEYS+['model','commodity_id']).any()
    expanded['fractional_eligible']=1/expanded.commodity_count
    expanded['fractional_slots']=expanded.top5_effective_slots/expanded.commodity_count
    expanded['fractional_contribution']=expanded.daily_top5_contribution/expanded.commodity_count
    split_sum=expanded.groupby(KEYS+['model'])[['fractional_slots','fractional_contribution']].sum()
    original=attribution.set_index(KEYS+['model']).sort_index()
    np.testing.assert_allclose(split_sum.fractional_slots,original.top5_effective_slots,atol=1e-12)
    np.testing.assert_allclose(split_sum.fractional_contribution,original.daily_top5_contribution,atol=1e-12)
    product=expanded.groupby(['model','commodity_id'],sort=True).agg(associated_stocks=('stock_id','nunique'),fractional_eligible_stock_dates=('fractional_eligible','sum'),
                 effective_top5_slots=('fractional_slots','sum'),contribution_sum=('fractional_contribution','sum')).reset_index()
    product['effective_selection_frequency']=product.effective_top5_slots/product.fractional_eligible_stock_dates
    product['top5_slot_share']=product.effective_top5_slots/(5*dates)
    product['mean_daily_contribution']=product.contribution_sum/dates
    for table in (stock,product):np.testing.assert_allclose(table.groupby('model').top5_slot_share.sum(),1,atol=1e-12)
    return stock,product


def contribution_changes(table,key):
    rows=[]
    for later,earlier in COMPARISONS:
        prev=table[table.model.eq(earlier)].set_index(key);after=table[table.model.eq(later)].set_index(key)
        assert prev.index.equals(after.index)
        delta=after[['mean_daily_contribution','top5_slot_share']]-prev[['mean_daily_contribution','top5_slot_share']]
        delta=delta.rename(columns={'mean_daily_contribution':'excess_contribution_change','top5_slot_share':'slot_share_change'}).reset_index()
        rows.append(delta.assign(comparison=f'{later}-{earlier}'))
    return pd.concat(rows,ignore_index=True)


def concentration(stock,product,changes):
    rows=[]
    for model,g in stock.groupby('model',sort=True):
        p=product[product.model.eq(model)];positive=g.mean_daily_contribution.clip(lower=0);gross=positive.sum()
        rows.append({'model':model,'top5_excess':g.mean_daily_contribution.sum(),'gross_positive_contribution':gross,
                     'top3_positive_contribution_share':positive.nlargest(3).sum()/gross if gross>0 else np.nan,
                     'top5_stocks_slot_share':g.top5_slot_share.nlargest(5).sum(),
                     'largest_commodity_slot_share':p.top5_slot_share.max(),'largest_slot_commodity':p.loc[p.top5_slot_share.idxmax(),'commodity_id']})
    out=[]
    for comparison,g in changes.groupby('comparison',sort=False):
        positive=g.excess_contribution_change.clip(lower=0);gross=positive.sum()
        out.append({'comparison':comparison,'net_top5_excess_change':g.excess_contribution_change.sum(),'gross_positive_change':gross,
                    'top3_positive_change_share':positive.nlargest(3).sum()/gross if gross>0 else np.nan})
    return pd.DataFrame(rows),pd.DataFrame(out)


def run(source=SOURCE,previous=PREVIOUS,out=OUTPUT):
    source,previous,out=Path(source),Path(previous),Path(out)
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    files=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
    old_paths=[previous/'experiment_config.json',previous/'round_metrics.csv',*[previous/f'{m}_200.txt' for m in MODELS]]
    old_hashes={str(p):hash_file(p) for p in old_paths}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.frozen2025_',dir=out.parent) as temp:
        temp=Path(temp);stage=temp/'data';stage.mkdir()
        config=freeze(previous,source,stage/'frozen_evaluation_config.json')
        # Frozen configuration and model hashes verified before reading the test sample.
        panel,pair,sessions,anchors=load_test(source)
        panel.to_parquet(temp/'panel.parquet',index=False)
        subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_test_worker',str(temp/'panel.parquet'),str(stage/'frozen_evaluation_config.json'),str(previous),str(temp/'predictions.parquet')],check=True)
        predictions=pd.read_parquet(temp/'predictions.parquet');expected=panel[predictions.columns[:6]]
        pd.testing.assert_frame_equal(predictions[expected.columns],expected,check_exact=True)
        assert not predictions.duplicated(KEYS).any() and predictions.prediction_date.nunique()==183
        daily,attr=evaluate_daily(predictions,anchors);summary=summarize_daily(daily);gains,gain_daily=compare_daily(daily,summary,sessions)
        commodity_daily,commodity=commodity_evaluation(pair,predictions)
        n=predictions.prediction_date.nunique();stock,product=aggregate_attribution(attr,pair,n)
        sc=contribution_changes(stock,'stock_id');pc=contribution_changes(product,'commodity_id');concentrated,change_concentration=concentration(stock,product,sc)
        aggregate=summary[summary.sampling.eq('overlapping')].set_index('model')
        for table in (stock,product):np.testing.assert_allclose(table.groupby('model').mean_daily_contribution.sum(),aggregate.Top5_excess,atol=1e-12)
        for table in (sc,pc):
            sums=table.groupby('comparison').excess_contribution_change.sum();expected_gain=gains[gains.sampling.eq('overlapping')].set_index('comparison').Top5_excess_change
            np.testing.assert_allclose(sums,expected_gain.reindex(sums.index),atol=1e-12)
        old2024=pd.read_csv(previous/'round_metrics.csv').query('iteration==200').set_index('model')
        cross=[]
        for m in MODELS:
            row={'model':m}
            for metric in METRICS:
                row[f'2024_{metric}']=old2024.loc[m,metric];row[f'2025_{metric}']=aggregate.loc[m,metric];row[f'change_{metric}']=row[f'2025_{metric}']-row[f'2024_{metric}']
            cross.append(row)
        assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
        assert old_hashes=={p:hash_file(Path(p)) for p in old_hashes}
        assert len(daily)==3*n and len(summary)==6 and len(commodity)==8
        tables={'sample_predictions':predictions,'daily_evaluation':daily,'overall_metrics':summary,'nonoverlap_daily':daily[daily.nonoverlap],
                'paired_comparisons':gains,'daily_paired_changes':gain_daily,'commodity_evaluation':commodity,'commodity_daily_evaluation':commodity_daily,
                'daily_top5_contributions':attr,'stock_top5_contributions':stock,'commodity_top5_contributions':product,
                'stock_contribution_changes':sc,'commodity_contribution_changes':pc,'concentration_summary':concentrated,
                'increment_concentration':change_concentration,'cross_year_comparison':pd.DataFrame(cross)}
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        audit={'passed':True,'training_performed':False,'model_count':3,'trees_per_model':200,'config_frozen_before_test':True,'model_hashes_and_feature_order_verified':True,
               'test_stock_count':49,'test_stock_date_samples':len(predictions),'test_prediction_dates':n,'test_pair_rows':len(pair),'same_keys_all_models':True,
               'label_boundary_violations':0,'fundamental_date_pit_violations':0,'commodity_date_pit_violations':0,'nonoverlap_dates':[str(d.date()) for d in anchors],
               'top5_slot_share_sums_to_one':True,'stock_and_commodity_contributions_reconcile':True,'old_artifacts_unchanged':True,'source_metadata_unchanged':True,
               '2024_existing_results_reused':True,'cross_year_exploratory':True,'contribution_definition':'Top5 fractional weight times stock return minus same-day pool return; divided equally among mapped commodities; average across all dates'}
        (stage/'experiment_audit.json').write_text(json.dumps(audit,indent=2)+'\n');stage.rename(out)
    print(summary[['sampling','model','Mean_RankIC','RankICIR','rank_mse','Top5_excess','Top10_excess']].to_string(index=False),flush=True)
    print(gains.to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--previous',type=Path,default=PREVIOUS);parser.add_argument('--output',type=Path,default=OUTPUT)
    a=parser.parse_args();run(a.source,a.previous,a.output)

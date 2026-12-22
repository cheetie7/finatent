"""Frozen epoch-17 commodity sequence comparison, 2024/25 only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.commodity.exposure_commodity_sequence import CommoditySequenceData, OUTPUT as DATA, SECONDARY, KEYS, TARGET, hash_file, market_sessions
from data.commodity.exposure_hierarchical_robustness import date_offsets, evaluate_section, summarize, statistics, paired_counts, SPECIAL, TOL, METRICS as OFFSET_METRICS
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from data.commodity.exposure_lightgbm_test_2025 import top_slot_weights
from data.commodity.exposure_single_factor_analysis import correlation
from models.commodity.exposure_commodity_lstm_trainer import CommodityLSTMTrainer, make_loader, PRIMARY
from models.commodity.exposure_commodity_lstm_experiment import OUTPUT as TRAINED
from models.commodity.exposure_neural_frozen_2025 import OUTPUT as BASE
from models.commodity.exposure_neural_report import metric_row, table, num, pct

OUTPUT=Path('experiments/commodity_v2/exposure_commodity_lstm_frozen_2025')
MODELS=('M6','M8','M9','M10','M11','M12')
PAIRS=(('M10','M6'),('M11','M8'),('M12','M9'))
PRIMARY_MODELS=('M4','Commodity')


def freeze(out):
    config=json.loads((TRAINED/'experiment_config.json').read_text())
    manifest=json.loads((DATA/'manifest.json').read_text())
    row=pd.read_csv(TRAINED/'selected_checkpoints.csv').query("selection=='best_hierarchical_rankic'").iloc[0]
    path=TRAINED/row.checkpoint
    assert row.epoch==17 and path.name=='best_hierarchical_rankic.pt'
    assert hash_file(path)==row.sha256==hash_file(TRAINED/'epoch_017.pt')
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['epoch']==17 and state['config']==config['training']
    assert state['dataset_manifest_sha256']==config['dataset_manifest_sha256']==hash_file(DATA/'manifest.json')
    assert config['preprocessing']==manifest['preprocessing']
    assert config['secondary_models']==SECONDARY
    hashes=config['source_sha256'].copy()
    for p in [path,TRAINED/'experiment_config.json',TRAINED/'selected_checkpoints.csv',TRAINED/'validation_predictions.csv',
              TRAINED/'validation_metrics.csv',BASE/'sample_predictions.csv',BASE/'hierarchical_comparison.csv',
              BASE/'offset_dates.csv',BASE/'offset_metrics.csv',BASE/'removal_annual.csv',BASE/'positive_concentration.csv',
              BASE/'frozen_config.json']:
        hashes[str(p)]=hash_file(p)
    assert hashes=={p:hash_file(Path(p)) for p in hashes}
    frozen={'epoch':17,'checkpoint':str(path),'checkpoint_sha256':row.sha256,
            'secondary_models':{'M1':200,'M8':1,'M9':11},'individual_weight_hashes':manifest['frozen_individual_weights'],
            'configuration':config['training'],'preprocessing':config['preprocessing'],'source_sha256':hashes,
            'selection':'2024 mean hierarchical RankIC','training_allowed':False,'refit_allowed':False,'exploratory':True}
    (out/'frozen_config.json').write_text(json.dumps(frozen,indent=2)+'\n')
    return frozen,state


def predictions(out,frozen,state,device):
    data=CommoditySequenceData(include_test=True)
    assert data.manifest['preprocessing']==frozen['preprocessing']
    trainer=CommodityLSTMTrainer(data,out,frozen['configuration']|{'device':device})
    trainer.model.load_state_dict(state['model'],strict=True)
    loader=make_loader(data,'test',trainer.config,evaluation=True)
    test=trainer.predict(loader)
    assert len(test)==8851 and test.stock_id.nunique()==49 and test.prediction_date.nunique()==183
    assert test.group.nunique()==11 and test.prediction_date.dt.year.eq(2025).all()
    assert test.label_end_date.dt.year.eq(2025).all()
    val=pd.read_csv(TRAINED/'validation_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    meta=KEYS+['label_end_date',TARGET,'forward_return_60','group',*SECONDARY.values()]
    new_cols=[PRIMARY,*[f'{m}_score' for m in SECONDARY]]
    new=pd.concat([val[meta+new_cols],test[meta+new_cols]],ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    old=pd.read_csv(BASE/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip').sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(new[meta],old[meta],check_dtype=False,check_exact=True)
    frame=old.merge(new[KEYS+new_cols],on=KEYS,validate='one_to_one')
    assert len(frame)==17722 and not frame.duplicated(KEYS).any()
    assert np.isfinite(frame[[f'{m}_score' for m in MODELS]+[PRIMARY]]).all().all()
    print(f'Frozen epoch 17: {len(test)} test predictions on {trainer.device}',flush=True)
    return frame


def primary_evaluation(frame,rows):
    daily,groups=[],[]
    for day,g in frame.groupby('prediction_date',sort=True):
        group=g.groupby('group').agg(actual=('forward_return_60','mean'),target=(TARGET,'mean'),
                                    stocks=('stock_id','size'),M4=('M4_score','first'),Commodity=(PRIMARY,'first'))
        actual_rank=group.actual.rank(method='average',ascending=False)
        # Boundary ties in realized top three receive fractional membership, as with the existing Top-K rule.
        top3=top_slot_weights(group.actual,3)
        for model in PRIMARY_MODELS:
            scores=group[model].to_numpy(float)
            first=top_slot_weights(scores,1)
            predicted_rank=group[model].rank(method='average',ascending=False)
            pool=g.forward_return_60.mean()
            daily.append({'year':day.year,'prediction_date':day,'model':model,'groups':len(group),
                          'first_actual_return':first@group.actual.to_numpy(float),'pool_return':pool,
                          'first_excess':first@group.actual.to_numpy(float)-pool,'first_top3_rate':first@top3,
                          'first_actual_rank':first@actual_rank.to_numpy(float),
                          'equal_group_RankIC':correlation(group[model].rank(),group.target.rank()),
                          'equal_group_return_RankIC':correlation(group[model].rank(),group.actual.rank())})
            groups.append(pd.DataFrame({'group':group.index,'year':day.year,'prediction_date':day,'model':model,
                     'predicted_rank':predicted_rank.to_numpy(),'actual_rank':actual_rank.to_numpy(),
                     'first_weight':first,'actual_return':group.actual.to_numpy(float),'stocks':group.stocks.to_numpy()}))
    daily=pd.DataFrame(daily)
    details=pd.concat(groups,ignore_index=True)
    summary=daily.groupby(['year','model']).agg(dates=('prediction_date','size'),first_actual_return=('first_actual_return','mean'),
                    first_excess=('first_excess','mean'),first_top3_rate=('first_top3_rate','mean'),
                    first_actual_rank=('first_actual_rank','mean'),equal_group_RankIC=('equal_group_RankIC','mean'),
                    equal_group_return_RankIC=('equal_group_return_RankIC','mean')).reset_index()
    frequency=details.groupby(['year','model','group']).agg(available_dates=('prediction_date','size'),first_count=('first_weight','sum'),
                mean_predicted_rank=('predicted_rank','mean'),mean_actual_rank=('actual_rank','mean'),
                mean_actual_return=('actual_return','mean')).reset_index()
    frequency['first_frequency']=frequency.first_count/frequency.year.map(frame.groupby(frame.prediction_date.dt.year).prediction_date.nunique())
    frequency['first_frequency_when_present']=frequency.first_count/frequency.available_dates
    np.testing.assert_allclose(frequency.groupby(['year','model']).first_frequency.sum(),1,atol=1e-12)
    return daily,summary,details,frequency


def metrics(frame):
    prior=pd.read_csv(TRAINED/'validation_metrics.csv')
    base=pd.read_csv(BASE/'hierarchical_comparison.csv')
    models=(*PRIMARY_MODELS,*MODELS)
    rows=[]
    for year,g in frame.groupby(frame.prediction_date.dt.year):
        for m in models:
            if year==2024:
                entry=prior[prior.model.eq(m)].iloc[0].to_dict()
            else:
                entry=metric_row(g,m,17 if m in ('Commodity',*SECONDARY) else 200 if m in ('M4','M6') else 1 if m=='M8' else 11,f'{m}_score')
            rows.append(entry|{'year':year,'rank_mse':float(np.mean((g[f'{m}_score']-g[TARGET])**2)) if m in PRIMARY_MODELS else np.nan})
    rows=pd.DataFrame(rows)
    for r in rows[rows.model.isin(['M4','M6','M8','M9'])].itertuples():
        b=base[(base.year==r.year)&(base.model==r.model)].iloc[0]
        for f in ('Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10','Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate'):
            np.testing.assert_allclose(getattr(r,f),b[f],atol=1e-12)
    parts=pd.concat([rank_decomposition(rank_columns(g,models=models),year,models=models) for year,g in frame.groupby(frame.prediction_date.dt.year)],ignore_index=True)
    decomp=parts.groupby(['year','model']).agg(total_RankIC=('total_RankIC','mean'),
                between_contribution=('between_RankIC_contribution','mean'),within_contribution=('within_RankIC_contribution','mean'),
                between_correlation=('between_group_correlation','mean'),within_correlation=('within_group_correlation','mean')).reset_index()
    np.testing.assert_allclose(decomp.total_RankIC,decomp.between_contribution+decomp.within_contribution,atol=1e-12)
    rows=rows[['year','model','best_epoch','Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10','Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate','rank_mse']].merge(decomp,on=['year','model'],validate='one_to_one')
    np.testing.assert_allclose(rows.Mean_RankIC,rows.total_RankIC,atol=1e-12)
    daily,primary,group_daily,frequency=primary_evaluation(frame,rows)
    primary=rows[rows.model.isin(PRIMARY_MODELS)].merge(primary,on=['year','model'],validate='one_to_one')
    index=rows.set_index(['year','model'])
    comparisons=[]
    for year in (2024,2025):
        for m,b in PAIRS:
            r={'year':year,'comparison':f'{m}-{b}'}
            for k in ('Mean_RankIC','RankICIR','Top5_excess','Top10_excess','Top5_win_rate'):
                r[k+'_change']=index.loc[(year,m),k]-index.loc[(year,b),k]
            comparisons.append(r)
    return {'hierarchical_metrics':rows[rows.model.isin(MODELS)],'primary_metrics':primary,
            'rank_decomposition':decomp,'rank_decomposition_daily':parts,
            'primary_first_group_daily':daily,'primary_group_daily':group_daily,'primary_group_frequency':frequency,
            'paired_comparison':pd.DataFrame(comparisons)}


def robustness(frame):
    # The existing removal routine is reused with a different frozen primary key.
    scenarios={'full':(),**{ticker:(ticker,) for ticker in sorted(frame.stock_id.unique())},**SPECIAL}
    reviews=[]
    stock_attributes=[]
    group_attributes=[]
    for day,g in frame.groupby('prediction_date',sort=True):
        for scenario,removed in scenarios.items():
            reviews.extend(evaluate_section(day,g,scenario,removed,SECONDARY,base_models=(),primary_column=PRIMARY))
        y=g.forward_return_60.to_numpy(float)
        for model in MODELS:
            slots=top_slot_weights(g[f'{model}_score'])
            a=g[KEYS+['group']].copy()
            a['year']=day.year;a['model']=model;a['slots']=slots
            a['contribution']=slots/5*(y-y.mean())
            stock_attributes.append(a)
            by_group=a.groupby('group').slots.sum()
            group_attributes.append({'year':day.year,'prediction_date':day,'model':model,'selected_groups':int((by_group>0).sum()),
                                     'single_group':int((by_group>0).sum())==1,'largest_group_weight':by_group.max()/5})
    daily=pd.DataFrame(reviews)
    assert len(daily)==365*51*3
    expected=frame.groupby('prediction_date').size()
    for scenario,removed in scenarios.items():
        count=frame[frame.stock_id.isin(removed)].groupby('prediction_date').size().reindex(expected.index,fill_value=0)
        for model in SECONDARY:
            actual=daily[(daily.scenario==scenario)&(daily.model==model)].set_index('prediction_date').pool_stocks
            assert actual.equals(expected-count)
    annual=pd.DataFrame([{'year':y,'scenario':s,'model':m,**summarize(g)} for (y,s,m),g in daily.groupby(['year','scenario','model'])])
    full=annual.query("scenario=='full'").set_index(['year','model'])
    for c in ('RankIC','Top5_excess','Top10_excess'):
        annual[c+'_change']=annual[c]-annual.set_index(['year','model']).index.map(full[c])
    old_annual=pd.read_csv(BASE/'removal_annual.csv').query("model in ['M6','M8','M9']")
    annual=pd.concat([old_annual,annual],ignore_index=True)
    offsets=[]
    old_dates=pd.read_csv(BASE/'offset_dates.csv',parse_dates=['prediction_date','label_end_date'])
    calendar=market_sessions()
    for year,g in frame.groupby(frame.prediction_date.dt.year):
        sessions=calendar[calendar.year==year]
        assert ((sessions.get_indexer(g.label_end_date)-sessions.get_indexer(g.prediction_date))==60).all()
        for offset,dates in date_offsets(sessions,pd.DatetimeIndex(g.prediction_date.unique())).items():
            np.testing.assert_array_equal(dates,old_dates[(old_dates.year==year)&(old_dates.offset==offset)].prediction_date)
            d=daily[(daily.year==year)&(daily.scenario=='full')&daily.prediction_date.isin(dates)]
            for model,mg in d.groupby('model'):
                offsets.append({'year':year,'offset':offset,'model':model,**summarize(mg)})
    offset=pd.concat([pd.read_csv(BASE/'offset_metrics.csv').query("model in ['M6','M8','M9']"),pd.DataFrame(offsets)],ignore_index=True)
    offset_summary=[]
    for (y,m),g in offset.groupby(['year','model']):
        assert len(g)==60
        for field in OFFSET_METRICS:
            offset_summary.append({'year':y,'model':m,'metric':field,**statistics(g[field]),'positive_rate':g[field].gt(TOL).mean()})
    loo=annual[annual.scenario.isin(frame.stock_id.unique())]
    loo_summary=[]
    for (y,m),g in loo.groupby(['year','model']):
        assert len(g)==49
        loo_summary.append({'year':y,'model':m,**statistics(g.Top5_excess),'positive_count':int(g.Top5_excess.gt(TOL).sum())})
    attrs=pd.concat(stock_attributes,ignore_index=True)
    stock=attrs.groupby(['year','model','stock_id']).agg(contribution=('contribution','sum'),slots=('slots','sum')).reset_index()
    n=frame.groupby(frame.prediction_date.dt.year).prediction_date.nunique()
    stock['mean_contribution']=stock.contribution/stock.year.map(n)
    concentration=[]
    for (year,model),g in stock.groupby(['year','model']):
        positive=g.mean_contribution.clip(lower=0)
        concentration.append({'year':year,'model':model,'top3_positive_share':positive.nlargest(3).sum()/positive.sum() if positive.sum()>0 else np.nan,
                              'gross_positive':positive.sum(),'net_excess':g.mean_contribution.sum()})
    groups=attrs.groupby(['year','model','group']).agg(slots=('slots','sum'),contribution=('contribution','sum')).reset_index()
    groups['slot_share']=groups.slots/(5*groups.year.map(n))
    groups['mean_contribution']=groups.contribution/groups.year.map(n)
    np.testing.assert_allclose(groups.groupby(['year','model']).slot_share.sum(),1)
    # Each multi-commodity mapping contributes equally to its members.
    commodities=groups.assign(commodity=groups.group.str.split('|'),count=groups.group.str.count(r'\|')+1).explode('commodity')
    for c in ('slot_share','mean_contribution'):
        commodities[c]=commodities[c]/commodities['count']
    commodities=commodities.groupby(['year','model','commodity'])[['slot_share','mean_contribution']].sum().reset_index()
    gd=pd.DataFrame(group_attributes)
    gc=gd.groupby(['year','model']).agg(mean_selected_groups=('selected_groups','mean'),single_group_rate=('single_group','mean'),
                                       mean_largest_group_weight=('largest_group_weight','mean')).reset_index()
    return {'offset_dates':old_dates,'offset_metrics':offset,'offset_summary':pd.DataFrame(offset_summary),
            'offset_comparisons':paired_counts(offset,'offset',PAIRS),'removal_daily_new':daily,'removal_annual':annual,
            'loo_summary':pd.DataFrame(loo_summary),'loo_comparisons':paired_counts(loo,'scenario',PAIRS),
            'special_removal':annual[annual.scenario.isin(['full','600403.SH','000506.SZ','remove_both'])],
            'stock_contributions':stock,'positive_concentration':pd.DataFrame(concentration),
            'group_configuration':groups,'commodity_configuration':commodities,'group_concentration':gc,'group_concentration_daily':gd}


def run(out=OUTPUT,device='mps'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    frozen,state=freeze(out)
    frame=predictions(out,frozen,state,device)
    tables=metrics(frame)|robustness(frame)
    final=tables['hierarchical_metrics'].set_index(['year','model'])
    full=tables['removal_annual'].query("scenario=='full'").set_index(['year','model'])
    for c,ref in [('RankIC','Mean_RankIC'),('Top5_excess','Top5_excess'),('Top10_excess','Top10_excess')]:
        np.testing.assert_allclose(full[c],final.loc[full.index,ref],atol=1e-12)
    conc=tables['positive_concentration'].set_index(['year','model'])
    np.testing.assert_allclose(conc.net_excess,final.loc[conc.index,'Top5_excess'],atol=1e-12)
    prior=pd.read_csv(BASE/'positive_concentration.csv').set_index(['year','model'])
    existing=conc[conc.index.get_level_values('model').isin(['M6','M8','M9'])]
    np.testing.assert_allclose(existing.top3_positive_share,prior.loc[existing.index,'top3_positive_share'],atol=1e-12)
    assert frozen['source_sha256']=={p:hash_file(Path(p)) for p in frozen['source_sha256']}
    for name,df in {'sample_predictions':frame,**tables}.items():
        df.to_csv(out/f'{name}.csv',index=False)
    (out/'audit.json').write_text(json.dumps({'passed':True,'epoch':17,'device':device,'no_training':True,'no_refit':True,
        'test_samples':8851,'test_days':183,'stocks':49,'groups':11,'source_hashes_unchanged':True,'exact_keys_labels_secondary_scores':True,
        'baseline_metrics_reproduced':True,'removal_counts_verified':True,'offsets_per_year':60,'loo_per_year':49},indent=2)+'\n')
    print(tables['hierarchical_metrics'][['year','model','Mean_RankIC','Top5_excess','Top10_excess']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--device',default='mps')
    a=p.parse_args();run(a.output,a.device)

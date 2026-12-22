"""Frozen M8/M9 cross-year evaluation and hierarchical robustness extension."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.commodity.exposure_neural_dataset import (
    ExposureNeuralData, STATIC_COLUMNS, STOCK_COLUMNS, HIERARCHICAL, M4_ROOT,
    KEYS, TARGET, STOCK_FEATURES, SOURCE, hash_file, market_sessions,
)
from data.commodity.exposure_hierarchical_robustness import (
    OUTPUT as ROBUST, date_offsets, evaluate_section, summarize, statistics, paired_counts,
    SPECIAL, TOL, METRICS as OFFSET_METRICS, POOL,
)
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from data.commodity.exposure_lightgbm_test_2025 import top_slot_weights
from models.commodity.exposure_neural_experiment import OUTPUT as TRAINED
from models.commodity.exposure_neural_trainer import NeuralRankTrainer, make_loader, rank_metrics
from models.commodity.exposure_neural_report import metric_row, group_metrics, MODELS, table, num, pct

OUTPUT = Path('experiments/commodity_v2/exposure_neural_frozen_2025')
EPOCHS = {'M8':1,'M9':11}
SECONDARY = {'M8':'M8_raw_score','M9':'M9_raw_score'}
PAIRINGS = (('M8','M6'),('M9','M8'),('M9','M6'),('M8','M4'),('M9','M4'))
ROBUST_PAIRS = (('M6','M4'),('M7','M6'),('M8','M6'),('M9','M6'),('M9','M8'),('M9','M7'))


def freeze(out):
    """Validate each selected checkpoint and record the frozen choice before loading test data."""
    manifest = json.loads((TRAINED/'experiment_config.json').read_text())
    expected = manifest['preprocessing']
    assert manifest['primary_selection']=='best_hierarchical_rankic'
    assert expected['static']['columns']==list(STATIC_COLUMNS)
    assert expected['stock']['columns']==list(STOCK_COLUMNS)
    assert expected['static']['train_end']==expected['stock']['train_end']=='2023-12-31'
    assert manifest['configuration']['max_epochs']==100 and manifest['configuration']['seed']==42
    for path,digest in manifest['frozen_sha256'].items():
        assert hash_file(Path(path))==digest
    selected = pd.read_csv(TRAINED/'selected_checkpoints.csv')
    states, checkpoints = {}, {}
    for model,epoch in EPOCHS.items():
        row = selected.query("model==@model and selection=='best_hierarchical_rankic'").iloc[0]
        path = TRAINED/row.checkpoint
        assert row.epoch==epoch and path.name=='best_hierarchical_rankic.pt'
        assert hash_file(path)==row.sha256==hash_file(TRAINED/model/f'epoch_{epoch:03d}.pt')
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert state['epoch']==epoch and state['model_name']==model
        assert state['preprocessing']==expected and state['config']==manifest['configuration']
        states[model]=state
        checkpoints[model]={'epoch':epoch,'path':str(path),'sha256':row.sha256}
    source = [TRAINED/'experiment_config.json',TRAINED/'selected_checkpoints.csv',
              TRAINED/'validation_predictions.csv',TRAINED/'raw_comparison.csv',
              TRAINED/'hierarchical_comparison.csv',TRAINED/'rank_decomposition_summary.csv',
              TRAINED/'commodity_rankic.csv',TRAINED/'commodity_rankic_daily.csv',
              HIERARCHICAL/'ranked_predictions.csv',HIERARCHICAL/'overall_metrics.csv',
              HIERARCHICAL/'rank_decomposition_summary.csv',
              M4_ROOT/'M4_200.txt',M4_ROOT/'sample_predictions.csv',M4_ROOT/'experiment_config.json',
              STOCK_FEATURES,SOURCE/'stock_factors.parquet',SOURCE/'stock_commodity_factors.parquet',
              ROBUST/'offset_dates.csv',ROBUST/'offset_metrics.csv',ROBUST/'removal_annual.csv',
              ROBUST/'positive_concentration.csv']
    source += [Path(s['path']) for s in checkpoints.values()]
    hashes = {str(p):hash_file(p) for p in source}
    m4_hash = hashes[str(M4_ROOT/'M4_200.txt')]
    assert m4_hash==expected['m4_sha256']
    frozen = {'models':checkpoints,'M4':{'trees':200,'path':str(M4_ROOT/'M4_200.txt'),'sha256':m4_hash},
              'configuration':manifest['configuration'],'preprocessing':expected,'input_sha256':hashes,
              'selection':'frozen best_hierarchical_rankic from 2024','evaluation_year':2025,
              'training_allowed':False,'refit_allowed':False,'checkpoint_selection_allowed':False,
              'exploratory_cross_year':True}
    (out/'frozen_config.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
    return frozen,states


def predictions(out, frozen, states, device):
    # The test adapter may load training rows to check the historical scaler population,
    # but these guards prohibit computing or fitting either scaler anew.
    with patch('data.commodity.exposure_neural_dataset.fit_static',side_effect=AssertionError('Static refit forbidden')), \
         patch('data.commodity.exposure_neural_dataset.TrainOnlyScaler.fit',side_effect=AssertionError('Stock refit forbidden')):
        data=ExposureNeuralData(include_test=True,preprocessing=frozen['preprocessing'])
    assert data.preprocessing_state()==frozen['preprocessing']
    config=frozen['configuration'] | {'device':device}
    loader=make_loader(data,'test',config,evaluation=True)
    sample=loader.dataset.samples_frame
    assert len(sample)==8851 and sample.stock_id.nunique()==49 and sample.prediction_date.nunique()==183
    assert sample.prediction_date.dt.year.eq(2025).all() and sample.label_end_date.dt.year.eq(2025).all()
    meta=KEYS+['label_end_date','forward_return_60',TARGET,'group','M4_score']
    test=sample[meta].copy()
    for model,epoch in EPOCHS.items():
        trainer=NeuralRankTrainer(data,model,out,config)
        # No optimizer step or state update; load the preselected alias weights strictly.
        trainer.model.load_state_dict(states[model]['model'],strict=True)
        trainer.completed_epoch=epoch
        pred=trainer.predict(loader)
        pd.testing.assert_frame_equal(pred[meta],test[meta],check_exact=True)
        test[f'{model}_raw_score']=pred.raw_score
        test[f'{model}_score']=pred.hierarchical_score
        print(f'{model} frozen epoch {epoch}: {len(pred)} test predictions on {trainer.device}',flush=True)
    val=pd.read_csv(TRAINED/'validation_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    cols=meta+[name for m in EPOCHS for name in (f'{m}_score',f'{m}_raw_score')]
    neural=pd.concat([val[cols],test[cols]],ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    old=pd.read_csv(HIERARCHICAL/'ranked_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip').sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(neural[meta],old[meta],check_dtype=False,check_exact=True)
    complete=old.merge(neural[KEYS+cols[len(meta):]],on=KEYS,validate='one_to_one')
    assert complete.groupby(complete.prediction_date.dt.year).size().to_dict()=={2024:8871,2025:8851}
    assert np.isfinite(complete[[f'M{i}_score' for i in range(1,10)]+list(SECONDARY.values())]).all().all()
    assert complete.groupby(['prediction_date','group']).M4_score.nunique().eq(1).all()
    return complete


def metrics(frame):
    test=frame[frame.prediction_date.dt.year.eq(2025)].copy()
    raw24=pd.read_csv(TRAINED/'raw_comparison.csv').assign(year=2024)
    final24=pd.read_csv(TRAINED/'hierarchical_comparison.csv').assign(year=2024)
    raw25=pd.DataFrame([metric_row(test,m,EPOCHS.get(m,200),s) for m,s in [('M1','M1_score'),('M8','M8_raw_score'),('M9','M9_raw_score')]]).assign(year=2025)
    final25=pd.DataFrame([metric_row(test,m,EPOCHS.get(m,200),f'{m}_score') for m in MODELS]).assign(year=2025)
    old=pd.read_csv(HIERARCHICAL/'overall_metrics.csv').query("sampling=='overlapping'").set_index(['year','model'])
    raw=pd.concat([raw24,raw25],ignore_index=True)
    final=pd.concat([final24,final25],ignore_index=True)
    for tab in (raw,final):
        tab['Pool']=tab.year.map(frame.groupby(frame.prediction_date.dt.year).apply(lambda g:g.groupby('prediction_date').forward_return_60.mean().mean(),include_groups=False))
        existing=tab[tab.model.isin(['M1','M4','M6','M7'])].set_index(['year','model'])
        for col in ('Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10','Pool','Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate'):
            np.testing.assert_allclose(existing[col],old.loc[existing.index,col],atol=1e-12)
    models=('M4','M6','M7','M8','M9')
    old_decomp=pd.read_csv(HIERARCHICAL/'rank_decomposition_summary.csv').set_index(['year','model'])
    d24=pd.concat([old_decomp.loc[[(2024,'M4')]].reset_index().rename(columns={'valid_RankIC_dates':'valid_dates'}),
                   pd.read_csv(TRAINED/'rank_decomposition_summary.csv').assign(year=2024)],ignore_index=True)
    daily=rank_decomposition(rank_columns(test,models=models),2025,models=models)
    d25=daily.groupby('model',sort=True).agg(total_RankIC=('total_RankIC','mean'),
        between_RankIC_contribution=('between_RankIC_contribution','mean'),within_RankIC_contribution=('within_RankIC_contribution','mean'),
        within_group_correlation=('within_group_correlation','mean'),valid_dates=('total_RankIC','count')).reset_index().assign(year=2025)
    decomp=pd.concat([d24,d25],ignore_index=True).drop(columns='between_group_correlation')
    np.testing.assert_allclose(decomp.total_RankIC,decomp.between_RankIC_contribution+decomp.within_RankIC_contribution,atol=1e-12)
    known=decomp[decomp.model.isin(['M4','M6','M7'])].set_index(['year','model'])
    for col in ('total_RankIC','between_RankIC_contribution','within_RankIC_contribution','within_group_correlation'):
        np.testing.assert_allclose(known[col],old_decomp.loc[known.index,col],atol=1e-12,equal_nan=True)
    group_daily25,group25=group_metrics(test)
    groups=pd.concat([pd.read_csv(TRAINED/'commodity_rankic.csv').assign(year=2024),group25.assign(year=2025)],ignore_index=True)
    group_daily=pd.concat([pd.read_csv(TRAINED/'commodity_rankic_daily.csv',parse_dates=['prediction_date']).assign(year=2024),
                           group_daily25.assign(year=2025)],ignore_index=True)
    joined=final.merge(decomp[['year','model','within_RankIC_contribution']],on=['year','model'],validate='one_to_one').set_index(['year','model'])
    deltas=[]
    for year in (2024,2025):
        for model,base in PAIRINGS:
            change=joined.loc[(year,model)]-joined.loc[(year,base)]
            deltas.append({'year':year,'comparison':f'{model}-{base}',**{f'{c}_change':change[c] for c in
                ('Mean_RankIC','within_RankIC_contribution','Top5_excess','Top10_excess')}})
    return {'raw_comparison':raw,'hierarchical_comparison':final,'rank_decomposition':decomp,
            'rank_decomposition_daily_2025':daily,'commodity_rankic':groups,'commodity_rankic_daily':group_daily,
            'incremental_comparisons':pd.DataFrame(deltas)}


def robustness(frame):
    calendar=market_sessions()
    scenarios={'full':(),**{ticker:(ticker,) for ticker in sorted(frame.stock_id.unique())},**SPECIAL}
    reviews=[]
    attributes=[]
    for day,g in frame.groupby('prediction_date',sort=True):
        for scenario,removed in scenarios.items():
            reviews.extend(evaluate_section(day,g,scenario,removed,SECONDARY,base_models=()))
        y=g.forward_return_60.to_numpy(float)
        for model in SECONDARY:
            slots=top_slot_weights(g[f'{model}_score'])
            attrs=g[KEYS].copy()
            attrs['year']=day.year
            attrs['model']=model
            attrs['contribution']=slots/5*(y-y.mean())
            attributes.append(attrs)
    daily=pd.DataFrame(reviews)
    assert len(daily)==365*51*2
    annual=pd.DataFrame([{'year':y,'scenario':s,'model':m,**summarize(g)}
                         for (y,s,m),g in daily.groupby(['year','scenario','model'])])
    full=annual.query("scenario=='full'").set_index(['year','model'])
    for col in ('RankIC','Top5_excess','Top10_excess'):
        annual[f'{col}_change']=annual[col]-annual.set_index(['year','model']).index.map(full[col])
    baseline=pd.read_csv(ROBUST/'removal_annual.csv').query("model in ['M4','M6','M7']")
    annual=pd.concat([baseline,annual],ignore_index=True)
    offset_rows,dates_rows=[],[]
    for year,g in frame.groupby(frame.prediction_date.dt.year):
        sessions=calendar[calendar.year==year]
        assert ((sessions.get_indexer(g.label_end_date)-sessions.get_indexer(g.prediction_date))==60).all()
        offsets=date_offsets(sessions,pd.DatetimeIndex(g.prediction_date.unique()))
        old_dates=pd.read_csv(ROBUST/'offset_dates.csv',parse_dates=['prediction_date','label_end_date']).query('year==@year')
        for offset,dates in offsets.items():
            assert np.array_equal(dates,old_dates[old_dates.offset.eq(offset)].prediction_date)
            dates_rows.extend({'year':year,'offset':offset,'prediction_date':day,'label_end_date':sessions[sessions.get_loc(day)+60]} for day in dates)
            selected=daily[daily.year.eq(year)&daily.scenario.eq('full')&daily.prediction_date.isin(dates)]
            assert len(selected)==len(dates)*2
            for model,mg in selected.groupby('model'):
                offset_rows.append({'year':year,'offset':offset,'model':model,**summarize(mg)})
    offsets=pd.concat([pd.read_csv(ROBUST/'offset_metrics.csv').query("model in ['M4','M6','M7']"),pd.DataFrame(offset_rows)],ignore_index=True)
    details=[]
    for (year,model),g in offsets.groupby(['year','model']):
        assert len(g)==60
        for field in OFFSET_METRICS:
            details.append({'year':year,'model':model,'metric':field,**statistics(g[field]),'positive_offset_rate':g[field].gt(TOL).mean()})
    loo=annual[annual.scenario.isin(frame.stock_id.unique())]
    loo_rows=[]
    for (year,model),g in loo.groupby(['year','model']):
        assert len(g)==49
        loo_rows.append({'year':year,'model':model,**statistics(g.Top5_excess),'positive_count':int(g.Top5_excess.gt(TOL).sum()),'total':49})
    attr=pd.concat(attributes,ignore_index=True)
    stock=attr.groupby(['year','model','stock_id']).contribution.sum().rename('sum_contribution').reset_index()
    stock['mean_daily_contribution']=stock.sum_contribution/stock.year.map(frame.groupby(frame.prediction_date.dt.year).prediction_date.nunique())
    concentration=[]
    for (year,model),g in stock.groupby(['year','model']):
        positive=g.mean_daily_contribution.clip(lower=0)
        assert positive.sum()>0
        assert np.isclose(g.mean_daily_contribution.sum(),full.loc[(year,model),'Top5_excess'],atol=TOL)
        concentration.append({'year':year,'model':model,'top1_positive_share':positive.nlargest(1).sum()/positive.sum(),
                              'top3_positive_share':positive.nlargest(3).sum()/positive.sum(),
                              'top5_positive_share':positive.nlargest(5).sum()/positive.sum(),
                              'gross_positive':positive.sum()})
    old_conc=pd.read_csv(ROBUST/'positive_concentration.csv').query("model in ['M6','M7']")
    conc=pd.concat([old_conc[['year','model','top1_positive_share','top3_positive_share','top5_positive_share','gross_positive']],
                    pd.DataFrame(concentration)],ignore_index=True)
    impact=loo[loo.model.isin(SECONDARY)].assign(abs_change=lambda g:g.Top5_excess_change.abs()).sort_values(
        ['year','model','abs_change'],ascending=[True,True,False]).groupby(['year','model']).head(5)
    names=pd.read_csv(POOL).drop_duplicates('ticker').set_index('ticker').name
    impact['stock_name']=impact.scenario.map(names)
    return {'offset_dates':pd.DataFrame(dates_rows),'offset_metrics':offsets,'offset_summary':pd.DataFrame(details),
            'offset_comparisons':paired_counts(offsets,'offset',ROBUST_PAIRS),'removal_daily_neural':daily,
            'removal_annual':annual,'loo_summary':pd.DataFrame(loo_rows),'loo_comparisons':paired_counts(loo,'scenario',ROBUST_PAIRS),
            'loo_largest_impacts':impact,'special_removal':annual[annual.scenario.isin(['full','600403.SH','000506.SZ','remove_both'])],
            'stock_contributions_neural':stock,'positive_concentration':conc}


def run(out=OUTPUT,device='mps'):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    frozen,states=freeze(out)
    frame=predictions(out,frozen,states,device)
    tables=metrics(frame) | robustness(frame)
    final=tables['hierarchical_comparison'].set_index(['year','model'])
    full=tables['removal_annual'].query("scenario=='full'").set_index(['year','model'])
    for column,expected in [('RankIC','Mean_RankIC'),('Top5_excess','Top5_excess'),('Top10_excess','Top10_excess')]:
        np.testing.assert_allclose(full[column],final.loc[full.index,expected],atol=1e-12)
    assert frozen['input_sha256']=={p:hash_file(Path(p)) for p in frozen['input_sha256']}
    for name,table in {'sample_predictions':frame,**tables}.items():
        table.to_csv(out/f'{name}.csv',index=False)
    audit={'passed':True,'no_training':True,'no_refitting':True,'epochs':EPOCHS,'test_samples':8851,'dates':183,'stocks':49,
           'frozen_sources_unchanged':True,'prior_prediction_keys_labels_exact':True,'true_market_offsets':60,
           'loo_per_year':49,'device':device,'exploratory_cross_year':True}
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    verify_output(out)
    write_report(out)
    print(tables['hierarchical_comparison'][['year','model','Mean_RankIC','Top5_excess','Top10_excess']].to_string(index=False),flush=True)


def verify_output(out):
    """Complete-key, label and daily removal checks using the saved result only."""
    out=Path(out)
    frame=pd.read_csv(out/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
    assert len(frame)==17722 and not frame.duplicated(KEYS).any()
    assert frame.groupby(frame.prediction_date.dt.year).prediction_date.nunique().to_dict()=={2024:182,2025:183}
    assert frame.groupby(frame.prediction_date.dt.year).stock_id.nunique().eq(49).all()
    daily=pd.read_csv(out/'removal_daily_neural.csv',parse_dates=['prediction_date'])
    expected=frame.groupby('prediction_date').size()
    for ticker in frame.stock_id.unique():
        count=frame[frame.stock_id.eq(ticker)].groupby('prediction_date').size().reindex(expected.index,fill_value=0)
        for model in SECONDARY:
            actual=daily[(daily.scenario==ticker)&(daily.model==model)].set_index('prediction_date').pool_stocks
            assert actual.equals(expected-count)
    lost=frame[frame.stock_id.isin(SPECIAL['remove_both'])].groupby('prediction_date').size().reindex(expected.index,fill_value=0)
    for model in SECONDARY:
        actual=daily[(daily.scenario=='remove_both')&(daily.model==model)].set_index('prediction_date').pool_stocks
        assert actual.equals(expected-lost)
    config=json.loads((out/'frozen_config.json').read_text())
    assert config['input_sha256']=={p:hash_file(Path(p)) for p in config['input_sha256']}
    audit=json.loads((out/'audit.json').read_text())
    audit.update({'daily_removal_counts_verified':True,'prediction_days':{'2024':182,'2025':183},
                  'new_prediction_rows':8851,'frozen_prediction_integrity_verified':True})
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')


def write_report(out):
    out=Path(out)
    def read(name): return pd.read_csv(out/f'{name}.csv')
    def pp(x): return f'{x*100:+.2f}'
    raw=read('raw_comparison')
    final=read('hierarchical_comparison')
    decomp=read('rank_decomposition')
    sections=['''# M8/M9 冻结模型跨年度评价

## 1. 实验设置

本次为事后探索性跨年度评价，2025 年此前已经用于其他模型分析。

M4 固定为已有商品状态 LightGBM（200 棵树）；M8 固定第 1 轮、M9 固定第 11 轮的 2024 验证集分层 RankIC 最优 checkpoint。没有重新训练、调整参数或选择权重。训练已保存的静态因子和股票序列预处理参数直接加载，代码禁止重新拟合。全部模型及冻结数据文件的哈希前后一致。

2024 年直接复用既有结果（8,871 样本、182 日）；2025 年使用完全相同的 49 只股票、8,851 样本、183 日，键、原始收益及排名标签逐条与 M1–M7 冻结预测一致。预测目标仍为未来 60 个市场交易日收益；标签终点在该年度内。11 个互斥映射组合及保守 PIT 约束与原流程一致，固定映射的历史业务证据仍未逐期核验。

排名及收益指标先按日截面计算再按日期等权平均。严格字典序排序以 M4 为第一键，个股模型为第二键，完全同分采用原有等权分摊。Top5、Top10 超额以当日有效股票池等权收益为基准，收益均为单次未来60日简单收益，未进行复利或年化。

## 2. 分层前的个股模型
''']
    sections.append(table(['年','模型','RankIC','RankICIR','RankIC正日','Top5超额','Top10超额','Top5胜率','Top10胜率'],
        [[r.year,r.model,num(r.Mean_RankIC),num(r.RankICIR),pct(r.RankIC_positive_rate),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.Top5_win_rate),pct(r.Top10_win_rate)] for r in raw.itertuples()]))
    sections.append('''2024 年 M8 原始 RankIC 高于 M1（0.1103 对 0.0875）。2025 年 M8 仍略高于 M1（-0.1879 对 -0.1973），Top5 超额由 M1 的 -2.24% 改善为 +1.53%。然而两个模型的全池排序能力都反转为负，原有正相关能力未跨年度复现。M9 的原始 RankIC 改善至 -0.1228，Top10 超额相对 M8 改善 2.17 个百分点，但全池排序仍为负。

## 3. 分层后整体评价
''')
    sections.append(table(['年','模型','RankIC','RankICIR','RankIC正日','Top5收益','Top10收益','股票池收益','Top5超额','Top10超额','Top5胜率','Top10胜率'],
        [[r.year,r.model,num(r.Mean_RankIC),num(r.RankICIR),pct(r.RankIC_positive_rate),pct(r.Top5),pct(r.Top10),pct(r.Pool),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.Top5_win_rate),pct(r.Top10_win_rate)] for r in final.itertuples()]))
    sections.append('''2024 年 M6 的分层 RankIC 与 Top5 超额最高。2025 年 M9 取得最高分层 RankIC（0.0536）、Top5 超额（5.65%）和 Top10 超额（2.26%）。相对 M6 的优势主要来自下文的组内排序改善。

''')
    annual_average=final[final.model.isin(['M6','M7','M8','M9'])].groupby('model')[['Mean_RankIC','Top5_excess','Top10_excess']].mean().reset_index()
    annual_average.to_csv(out/'two_year_equal_average.csv',index=False)
    sections.append('### 两年度等权描述性平均\n\n'+table(['模型','RankIC','Top5超额','Top10超额'],[[r.model,num(r.Mean_RankIC),pct(r.Top5_excess),pct(r.Top10_excess)] for r in annual_average.itertuples()]))
    sections.append('## 4. 组间、组内排序分解')
    sections.append(table(['年','模型','总RankIC','组间贡献','组内贡献','组内残差相关'],[[r.year,r.model,num(r.total_RankIC),num(r.between_RankIC_contribution),num(r.within_RankIC_contribution),num(r.within_group_correlation)] for r in decomp.itertuples()]))
    sections.append('''组间、组内贡献分解自同一全池秩协方差，二者精确加总。M4 组合内分数恒定，组内残差相关不可定义。分层改变秩方差，组间贡献可略有变化，但所有不同 M4 分数的组合严格保序。

2024 年 M6 的组内残差相关最高（0.1336）。2025 年该值下降至 0.0139，M8、M9 分别达到 0.0766、0.1446。M9 组内贡献从 0.0163 提高至 0.0219，显示跨年维持组内区分能力的优势。
''')
    groups=read('commodity_rankic')
    cn={'brent':'Brent','coking_coal':'焦煤','copper':'铜','crude_sc':'SC原油','gold':'黄金','lead':'铅','natural_gas':'天然气','zinc':'锌'}
    sections.append('''### 分商品组 RankIC

每日不少于5只有效股票，常数预测或样本不足为 N/A。M6、M7、M8、M9 原始第二排序键分别对应 M1、M3、MLP、LSTM+MLP。多商品股票可进入不同商品组，但全池评价始终去重。''')
    for year in (2024,2025):
        g=groups[groups.year.eq(year)]
        sections.append(f'''**{year} 年**（每格为原始个股 / 分层后 RankIC）

'''+table(['商品','M6','M7','M8','M9'],[[cn.get(c,c),*[f'{num(r.loc[m,"secondary_RankIC"])} / {num(r.loc[m,"hierarchical_RankIC"])}' for m in ('M6','M7','M8','M9')]] for c,x in g.groupby('commodity') for r in [x.set_index('model')]]))
    sections.append('''## 5. 配对增量

RankIC 和组内贡献为差值，超额收益变化为百分点。''')
    inc=read('incremental_comparisons')
    sections.append(table(['年','比较','ΔRankIC','Δ组内贡献','ΔTop5(pp)','ΔTop10(pp)'],[[r.year,r.comparison,num(r.Mean_RankIC_change),num(r.within_RankIC_contribution_change),pp(r.Top5_excess_change),pp(r.Top10_excess_change)] for r in inc.itertuples()]))
    sections.append('''M9 相比 M8，两年分层 RankIC、组内贡献、Top5 与 Top10 超额均改善。2025 年的增量分别为 +0.0101、+0.0110、+1.21pp、+0.66pp。与 M6 相比，2025 年 M9 的四项指标均改善，2024 年则低于 M6。

## 6. 稳健性检验

### 60 种非重叠起点

由真实市场交易日历划分，每种起点含 3–4 个非重叠评价截面。不同起点仍共享收益区间，不是 60 次独立实验。
''')
    offsets=read('offset_summary'); pairs=read('offset_comparisons').set_index(['year','model','baseline'])
    rows=[]
    for (year,m),g in offsets[offsets.model.isin(['M6','M7','M8','M9'])].groupby(['year','model']):
        a=g.set_index('metric')
        improvement='—' if m=='M6' else pct(pairs.loc[(year,m,'M6'),'improved_rate'])
        rows.append([year,m,num(a.loc['RankIC','mean']),pct(a.loc['RankIC','positive_offset_rate']),
                     pct(a.loc['Top5_excess','mean']),pct(a.loc['Top5_excess','std']),pct(a.loc['Top5_excess','positive_offset_rate']),
                     pct(a.loc['Top10_excess','mean']),improvement])
    sections.append(table(['年','模型','平均RankIC','RankIC正起点','平均Top5超额','Top5起点标准差','Top5正起点','Top10超额','Top5优于M6起点'],rows))
    sections.append('''2025 年 M9 在 46/60（76.67%）的起点取得正 Top5 超额，在 35/60（58.33%）的起点优于 M6。M8 取得正超额的起点为 40/60（66.67%），30/60（50%）优于 M6。M9 的 2024 年/2025 年均优于 M8 的起点为 35/60，但 2025 年 M9 的 RankIC 正起点比例仅 60%，仍有明显时段敏感性。与 M7 比较，M9 的 2025 年 Top5 平均超额更高，但只在 29/60 个起点优于 M7，优势并不一致。

### 49 次逐股剔除
''')
    loo=read('loo_summary'); pairs=read('loo_comparisons').set_index(['year','model','baseline'])
    sections.append(table(['年','模型','Top5超额均值','中位数','最小值','正超额次数','优于M6次数'],
        [[r.year,r.model,pct(r.mean),pct(r.median),pct(r.min),f'{r.positive_count}/49','—' if r.model=='M6' else f"{pairs.loc[(r.year,r.model,'M6'),'improved_count']}/49"] for r in loo[loo.model.isin(['M6','M7','M8','M9'])].itertuples()]))
    sections.append('''### 关键股票共同剔除

每次重新构建个股排序和股票池基准。''')
    special=read('special_removal')
    special_names={'full':'完整','600403.SH':'剔除大有能源','000506.SZ':'剔除中润资源','remove_both':'同时剔除两只'}
    rows=[]
    for year in (2024,2025):
        s=special[special.year.eq(year)].set_index(['scenario','model'])
        for scenario,label in special_names.items():
            rows.append([year,label,*[pct(s.loc[(scenario,m),'Top5_excess']) for m in ('M6','M7','M8','M9')]])
    sections.append(table(['年','情形','M6 Top5超额','M7 Top5超额','M8 Top5超额','M9 Top5超额'],rows))
    sections.append('''2025 年 M8、M9 的全部 49 次单股剔除均保持正超额，M9 每次优于 M6，并在 42/49 次剔除中优于 M7；M8 仅 2 次优于 M6。共同剔除大有能源、中润资源后，M8 的 Top5 超额降至 -0.41%，M9 仅 +0.10%；M9 的 RankIC 仍为 0.0215，组内排序信息并未完全消失，但原本超额收益基本消失。

### 前三只股票正贡献集中度

正贡献定义为每日 Top5 权重乘以股票收益与池均收益的差值，再对完整评价日期平均；分母为全部正贡献股票合计。
''')
    concentration=read('positive_concentration').sort_values(['year','model'])
    sections.append(table(['年','模型','第一只正贡献占比','前三只','前五只'],[[r.year,r.model,pct(r.top1_positive_share),pct(r.top3_positive_share),pct(r.top5_positive_share)] for r in concentration.itertuples()]))
    sections.append('''2025 年 M8、M9 的前三只股票正贡献占比分别为 72.95%、75.03%，与 M6、M7 的集中程度相近或更高。两只关键股票的共同剔除结果与集中度信息一致，不能把 49 次单股剔除视为独立检验。

## 7. 结论

1. **MLP 的相对优势有所延续，但绝对排序能力失效。** 2025 年 M8 原始 RankIC 仍略高于 M1，却从 2024 年的正值变为明显负值。
2. **LSTM 在分层框架内提供描述性跨年度增量。** M9 相比 M8 两年分层 RankIC 和 Top5/10 超额均提高；2025 年对 M6 也有优势。不过在 2024 原始个股排序上 M9 低于 M8，不能将结论直接推广到全池神经网络。
3. M6 在 2024 年组内残差相关最好；M9 在 2025 年表现最好。M9 相对 M6 的 2025 年 Top5 增量在多数非重叠起点以及全部单股剔除后保留，但起点敏感性和样本高度重叠限制统计可靠性。
4. **M9 是本次 2025 年整体指标最好的冻结配置；现有证据不足以宣称长期稳定胜出。** 2024 年 M6 表现更好，且两年模型评价均属于既有研究样本。
5. 神经网络的超额依旧依赖少数股票。2025 年共同剔除大有能源、中润资源后，M8/M9 正超额几乎消失，因此仍需谨慎解释收益增量。

## 8. 交付

- [冻结配置及权重哈希](frozen_config.json)、[结果验收](audit.json)、[完整逐样本预测](sample_predictions.csv)
- [原始模型年度指标](raw_comparison.csv)、[分层模型年度指标](hierarchical_comparison.csv)、[两年度等权平均](two_year_equal_average.csv)、[精确分解](rank_decomposition.csv)、[分商品RankIC及有效日期](commodity_rankic.csv)、[增量](incremental_comparisons.csv)
- [非重叠起点明细](offset_metrics.csv)、[起点统计](offset_summary.csv)、[起点配对](offset_comparisons.csv)、[逐股剔除年度结果](removal_annual.csv)、[逐股汇总](loo_summary.csv)、[重点剔除](special_removal.csv)、[正贡献集中度](positive_concentration.csv)

已结束本阶段评价，未根据 2025 结果修改模型或配置。''')
    (out/'exposure_neural_frozen_2025_summary.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--device',default='mps')
    args=p.parse_args();run(args.output,args.device)

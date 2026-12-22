"""Post-holdout sensitivity analysis of frozen hierarchical stock rankings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data.commodity.exposure_factors import CALENDAR, hash_file
from data.commodity.exposure_hierarchical_ranking import OUTPUT as PREVIOUS, lexicographic_rank
from data.commodity.exposure_lightgbm_test_2025 import top_slot_weights
from data.commodity.exposure_single_factor_analysis import correlation

OUTPUT = Path('experiments/commodity_v2/exposure_hierarchical_robustness')
POOL = Path('data/commodity/stock_pool.csv')
MODELS = ('M1', 'M3', 'M4', 'M6', 'M7')
PAIRS = tuple((m, b) for m in ('M6', 'M7') for b in ('M1', 'M3', 'M4')) + (('M7', 'M6'),)
METRICS = ('RankIC', 'Top5', 'Top5_excess', 'Top10_excess', 'Top5_win_rate', 'Top5_win_count')
SPECIAL = {'remove_both': ('600403.SH', '000506.SZ')}
TOL = 1e-12


def date_offsets(sessions, dates):
    """Select every 60th actual market session, filtering by whole-window eligibility."""
    eligible = sessions[:-60]
    assert set(dates) == set(eligible)
    return {offset: eligible[offset::60] for offset in range(60)}


def summarize(frame):
    return {'RankIC': frame.RankIC.mean(), 'Top5': frame.Top5.mean(),
            'Top5_excess': frame.Top5_excess.mean(), 'Top10': frame.Top10.mean(),
            'Top10_excess': frame.Top10_excess.mean(), 'Pool': frame.Pool.mean(),
            'Top5_win_count': int(frame.Top5_excess.gt(TOL).sum()),
            'Top5_win_rate': frame.Top5_excess.gt(TOL).mean(),
            'Top10_win_rate': frame.Top10_excess.gt(TOL).mean(),
            'dates': len(frame), 'valid_rankic_dates': int(frame.RankIC.notna().sum()),
            'samples': int(frame.pool_stocks.sum())}


def evaluate_section(day, g, scenario, removed, secondary_columns=None, base_models=('M1','M3','M4'), primary_column='M4_score'):
    """Re-rank strictly from surviving original scores and recompute the pool."""
    selected = g.loc[~g.stock_id.isin(removed)]
    y = selected.forward_return_60.to_numpy(float)
    target_rank = rankdata(y)
    pool = y.mean()
    primary = selected[primary_column].to_numpy(float)
    if secondary_columns is None:
        secondary_columns = {'M6':'M1_score','M7':'M3_score'}
    scores = {model: selected[f'{model}_score'].to_numpy(float) for model in base_models}
    for model,column in secondary_columns.items():
        scores[model] = lexicographic_rank(primary,selected[column].to_numpy(float))
    assert len(y) >= 20
    if len(selected) == len(g):
        # Verify full and absent-stock-date ranks reproduce the stored predictions.
        for model in secondary_columns:
            np.testing.assert_allclose(scores[model], selected[f'{model}_score'], rtol=0, atol=TOL)
    rows = []
    for model, score in scores.items():
        top5 = top_slot_weights(score, 5) @ y / 5
        top10 = top_slot_weights(score, 10) @ y / 10
        rows.append({'year': day.year, 'prediction_date': day, 'scenario': scenario,
                     'model': model, 'pool_stocks': len(y), 'Pool': pool,
                     'RankIC': correlation(rankdata(score), target_rank),
                     'Top5': top5, 'Top10': top10,
                     'Top5_excess': top5-pool, 'Top10_excess': top10-pool})
    return rows


def statistics(values):
    v = pd.Series(values).dropna()
    return {'mean': v.mean(), 'median': v.median(), 'std': v.std(ddof=1),
            'q25': v.quantile(.25), 'q75': v.quantile(.75),
            'min': v.min(), 'max': v.max(), 'valid_count': len(v)}


def paired_counts(table, key, pairs=PAIRS):
    rows = []
    for year, g in table.groupby('year'):
        wide = g.pivot(index=key, columns='model', values='Top5_excess')
        for model, base in pairs:
            delta = wide[model] - wide[base]
            rows.append({'year': year, 'model': model, 'baseline': base,
                         'improved_count': int(delta.gt(TOL).sum()), 'total': len(delta),
                         'improved_rate': delta.gt(TOL).mean(),
                         'tied_count': int(delta.abs().le(TOL).sum()),
                         'mean_delta': delta.mean(), 'min_delta': delta.min()})
    return pd.DataFrame(rows)


def main(previous=PREVIOUS, out=OUTPUT):
    previous, out = Path(previous), Path(out)
    if out.exists():
        raise FileExistsError(out)
    inputs = [previous / name for name in ('ranked_predictions.csv', 'daily_evaluation.csv',
              'overall_metrics.csv', 'stock_top5_contributions.csv', 'commodity_top5_contributions.csv')]
    inputs += [Path(CALENDAR), POOL]
    hashes = {str(path): hash_file(path) for path in inputs}
    pred = pd.read_csv(inputs[0], parse_dates=['prediction_date', 'label_end_date'], float_precision='round_trip')
    old_daily = pd.read_csv(inputs[1], parse_dates=['prediction_date'], float_precision='round_trip')
    old_overall = pd.read_csv(inputs[2], float_precision='round_trip')
    assert len(pred) == 17722 and pred.stock_id.nunique() == 49 and not pred.duplicated(['stock_id','prediction_date']).any()
    assert pred.groupby(pred.prediction_date.dt.year).size().to_dict() == {2024:8871,2025:8851}
    assert pred.groupby(pred.prediction_date.dt.year).stock_id.nunique().eq(49).all()
    assert pred.group.nunique() == 11
    assert pred.groupby(['prediction_date', 'group']).M4_score.nunique().eq(1).all()
    assert np.isfinite(pred[['forward_return_60']+[f'{m}_score' for m in MODELS]]).all().all()
    calendar = pd.read_parquet(CALENDAR, columns=['trade_date', 'is_open'])
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open, 'trade_date']).sort_values().unique())
    offset_rows, dates_rows = [], []
    for year, g in pred.groupby(pred.prediction_date.dt.year):
        year_sessions = sessions[sessions.year == year]
        assert (year_sessions.get_indexer(g.label_end_date) - year_sessions.get_indexer(g.prediction_date) == 60).all()
        assert g.label_end_date.dt.year.eq(year).all()
        offsets = date_offsets(year_sessions, pd.DatetimeIndex(g.prediction_date.unique()))
        daily = old_daily[old_daily.year.eq(year)&old_daily.model.isin(MODELS)]
        for offset, dates in offsets.items():
            assert len(dates) >= 3 and np.all(np.diff(year_sessions.get_indexer(dates)) == 60)
            dates_rows.extend({'year':year, 'offset':offset, 'prediction_date':day,
                               'label_end_date':year_sessions[year_sessions.get_loc(day)+60]} for day in dates)
            frame = daily[daily.prediction_date.isin(dates)]
            assert len(frame) == len(dates)*len(MODELS)
            for model, mg in frame.groupby('model'):
                offset_rows.append({'year':year,'offset':offset,'model':model,**summarize(mg)})
    offset = pd.DataFrame(offset_rows)
    offset_dates = pd.DataFrame(dates_rows)
    assert not offset_dates.duplicated(['year','prediction_date']).any() and len(offset_dates)==365
    assert len(offset)==600
    # Offset zero must reproduce the earlier non-overlap evaluation.
    o = old_overall.query("sampling=='nonoverlapping' and model in @MODELS").set_index(['year','model']).sort_index()
    z = offset.query("offset==0").set_index(['year','model']).sort_index()
    for col, prior in [('RankIC','Mean_RankIC'),('Top5','Top5'),('Top5_excess','Top5_excess'),('Top10_excess','Top10_excess'),('Top5_win_rate','Top5_win_rate')]:
        np.testing.assert_allclose(z[col],o[prior],atol=TOL)
    offset_summary = []
    for (year,model), g in offset.groupby(['year','model']):
        for metric in METRICS:
            offset_summary.append({'year':year,'model':model,'metric':metric,**statistics(g[metric]),
                                   'positive_offset_rate':g[metric].gt(TOL).mean()})
    offset_paired = paired_counts(offset,'offset')
    tickers = sorted(pred.stock_id.unique())
    scenarios = {'full': (), **{ticker:(ticker,) for ticker in tickers}, **SPECIAL}
    reviews = []
    for day, g in pred.groupby('prediction_date',sort=True):
        for scenario, removed in scenarios.items():
            reviews.extend(evaluate_section(day,g,scenario,removed))
    daily = pd.DataFrame(reviews)
    assert len(daily)==365*51*5
    baseline = daily.query("scenario=='full'").set_index(['year','prediction_date','model']).sort_index()
    prior = old_daily[old_daily.model.isin(MODELS)].set_index(['year','prediction_date','model']).sort_index()
    for col in ('RankIC','Top5','Top10','Pool','Top5_excess','Top10_excess'):
        np.testing.assert_allclose(baseline[col],prior[col],atol=TOL,equal_nan=True)
    assert baseline.pool_stocks.equals(prior.pool_stocks)
    # A single removal decreases a day's pool size only if it was present on that day.
    expected = pred.groupby('prediction_date').size()
    for ticker in tickers:
        chosen = daily[(daily.scenario==ticker)&(daily.model=='M1')].set_index('prediction_date')
        count = pred[pred.stock_id==ticker].groupby('prediction_date').size().reindex(expected.index,fill_value=0)
        assert chosen.pool_stocks.equals(expected-count)
    annual = pd.DataFrame([{'year':y,'scenario':s,'model':m,**summarize(g)}
                           for (y,s,m),g in daily.groupby(['year','scenario','model'])])
    full = annual.query("scenario=='full'").set_index(['year','model'])
    for metric in ('RankIC','Top5_excess','Top10_excess'):
        annual[f'{metric}_change'] = annual[metric]-annual.set_index(['year','model']).index.map(full[metric])
    loo = annual[annual.scenario.isin(tickers)]
    loo_summary = []
    for (y,m),g in loo.groupby(['year','model']):
        assert len(g)==49
        loo_summary.append({'year':y,'model':m,**statistics(g.Top5_excess),
                            'positive_count':int(g.Top5_excess.gt(TOL).sum()),'total':49,
                            'baseline_Top5_excess':full.loc[(y,m),'Top5_excess']})
    loo_pairs = paired_counts(loo,'scenario')
    impact = loo.assign(absolute_change=loo.Top5_excess_change.abs()).sort_values(
        ['year','model','absolute_change'],ascending=[True,True,False]).groupby(['year','model']).head(5)
    names = pd.read_csv(POOL).drop_duplicates('ticker').set_index('ticker').name
    impact = impact.assign(stock_name=impact.scenario.map(names))
    stock = pd.read_csv(inputs[3]);stock['stock_name']=stock.stock_id.map(names)
    commodity = pd.read_csv(inputs[4])
    concentration = []
    for (year, model), g in stock.groupby(['year','model']):
        positive = g.mean_daily_contribution.clip(lower=0)
        gross = positive.sum()
        most = g.loc[g.effective_selection_frequency.idxmax()]
        most_slots = g.loc[g.effective_top5_slots.idxmax()]
        concentration.append({'year':year,'model':model,**{f'top{k}_positive_share':positive.nlargest(k).sum()/gross for k in (1,3,5)},
                              'gross_positive':gross,'top_frequency_stock':most.stock_id,'top_frequency_name':most.stock_name,
                              'effective_selection_frequency':most.effective_selection_frequency,
                              'frequency_selected_dates':most.selected_dates,'frequency_eligible_dates':most.eligible_dates,
                              'top_slot_stock':most_slots.stock_id,'top_slot_name':most_slots.stock_name,
                              'top_slot_share':most_slots.top5_slot_share})
    concentration = pd.DataFrame(concentration)
    selection = old_daily[old_daily.model.isin(('M6','M7'))].copy()
    regimes = pd.DataFrame([{'year':y,'model':m,'single_group':single,'dates':len(g),
                             'mean_excess':g.Top5_excess.mean(),'std_excess':g.Top5_excess.std(ddof=1),
                             'mean_Top5':g.Top5.mean(),'std_Top5':g.Top5.std(ddof=1),
                             'win_rate':g.Top5_excess.gt(TOL).mean()}
                            for (y,m,single),g in selection.groupby(['year','model','Top5_single_exclusive_group'])])
    assert hashes == {str(path): hash_file(path) for path in inputs}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.robustness_', dir=out.parent) as temp:
        stage = Path(temp)/'data'; stage.mkdir()
        for name, frame in {'offset_dates':offset_dates,'offset_metrics':offset,'offset_summary':pd.DataFrame(offset_summary),
                            'offset_comparisons':offset_paired,'removal_daily':daily,'removal_annual':annual,
                            'loo_summary':pd.DataFrame(loo_summary),'loo_comparisons':loo_pairs,'loo_largest_impacts':impact,
                            'special_removal':annual[annual.scenario.isin(['full','600403.SH','000506.SZ','remove_both'])],
                            'stock_contributions':stock,'commodity_contributions':commodity,
                            'positive_concentration':concentration,'single_group_comparison':regimes}.items():
            frame.to_csv(stage/f'{name}.csv',index=False)
        audit={'pass':True,'no_training':True,'prior_inputs_sha256':hashes,'samples':{'2024':8871,'2025':8851},
               'exclusive_groups':11,'offsets_per_year':60,'calendar_label_distance':60,
               'offset_zero_reproduced':True,'full_daily_metrics_reproduced':True,
               'unique_single_stock_removals_per_year':49,'special_removed_together':['600403.SH','000506.SZ'],
               'comparison_tolerance':TOL,'exploratory_post_holdout':True}
        (stage/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        stage.rename(out)
    print(out, flush=True)


if __name__ == '__main__':
    main()

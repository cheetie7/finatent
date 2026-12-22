"""Two commodity-focused ablations and five-model cross-year evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_lightgbm_experiment import (SOURCE, OUTPUT as INITIAL, FEATURES, MODELS as ORIGINAL_MODELS,
    MARKET_FACTORS, EXPOSURE_FACTORS, TARGET, KEYS, prepare_panel, top_mean_with_ties, hash_file)
from data.commodity.exposure_lightgbm_rounds import OUTPUT as ROUNDS, check_previous
from data.commodity.exposure_lightgbm_test_2025 import (OUTPUT as TEST, load_test, evaluate_daily, summarize_daily,
    commodity_evaluation, aggregate_attribution, top_slot_weights)
from data.commodity.exposure_lightgbm_failure_diagnostics import (OUTPUT as DIAGNOSTICS, group_configuration, rank_decomposition)
from data.commodity.exposure_single_factor_analysis import fixed_dates

OUTPUT=Path('experiments/commodity_v2/exposure_commodity_only_ablation')
NEW_FEATURES={'M4':tuple(MARKET_FACTORS),'M5':tuple(MARKET_FACTORS)+tuple(EXPOSURE_FACTORS)}
MODELS=ORIGINAL_MODELS+tuple(NEW_FEATURES)
COMPARISONS=(('M5','M4'),('M3','M5'),('M2','M4'),('M5','M1'),('M3','M1'))
META=KEYS+['label_end_date','forward_return_60',TARGET,'commodity_count']


def verify_old(panel,predictions,models):
    a=panel[META].sort_values(KEYS).reset_index(drop=True);b=predictions[META].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)
    assert not predictions.duplicated(KEYS).any() and np.isfinite(predictions[[f'{m}_score' for m in models]]).all().all()


def score_diagnostics(predictions):
    rows=[]
    for day,g in predictions.groupby('prediction_date',sort=True):
        for model in MODELS:
            scores=g[f'{model}_score'].to_numpy(float);weights=top_slot_weights(scores)
            _,ties,slots=top_mean_with_ties(scores,g.forward_return_60.to_numpy(float),5)
            rows.append({'prediction_date':day,'model':model,'unique_scores':int(len(np.unique(scores))),'top5_cutoff_ties':ties,
                         'top5_cutoff_slots':slots,'top5_nonzero_stocks':int(np.count_nonzero(weights)),
                         'score_cross_section_std':float(np.std(scores,ddof=1))})
    return pd.DataFrame(rows)


def summaries(daily,year):
    result=summarize_daily(daily);extra=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for model,g in frame.groupby('model',sort=True):
            extra.append({'sampling':sampling,'model':model,'mean_unique_scores':g.unique_scores.mean(),'mean_top5_cutoff_ties':g.top5_cutoff_ties.mean(),
                          'mean_top5_nonzero_stocks':g.top5_nonzero_stocks.mean(),'max_top5_nonzero_stocks':int(g.top5_nonzero_stocks.max()),
                          'top5_more_than_5_days':int(g.top5_nonzero_stocks.gt(5).sum()),'mean_score_cross_section_std':g.score_cross_section_std.mean()})
    return result.merge(pd.DataFrame(extra),on=['sampling','model'],validate='one_to_one').assign(year=year)


def paired_comparisons(daily,summary,year):
    rows=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        stats=summary[summary.sampling.eq(sampling)].set_index('model')
        for later,earlier in COMPARISONS:
            left=frame[frame.model.eq(earlier)].set_index('prediction_date');right=frame[frame.model.eq(later)].set_index('prediction_date')
            assert left.index.equals(right.index) and left.pool_stocks.equals(right.pool_stocks)
            delta=right[['RankIC','Top5_excess','Top10_excess']]-left[['RankIC','Top5_excess','Top10_excess']]
            rank=delta.RankIC.dropna();t5=delta.Top5_excess
            rows.append({'year':year,'sampling':sampling,'comparison':f'{later}-{earlier}',
                         'RankIC_change':rank.mean(),'RankICIR_change':stats.loc[later,'RankICIR']-stats.loc[earlier,'RankICIR'],
                         'Top5_excess_change':t5.mean(),'Top10_excess_change':delta.Top10_excess.mean(),
                         'paired_RankIC_dates':len(rank),'RankIC_improvement_rate':rank.gt(0).mean() if len(rank) else np.nan,
                         'Top5_improvement_rate':t5.gt(0).mean(),'Top5_improved_dates':int(t5.gt(0).sum()),'RankIC_improved_dates':int(rank.gt(0).sum())})
    return pd.DataFrame(rows)


def check_old_metrics(summary,old24,old25):
    for year,old in ((2024,old24),(2025,old25)):
        actual=summary[summary.year.eq(year)&summary.sampling.eq('overlapping')&summary.model.isin(ORIGINAL_MODELS)].set_index('model').sort_index()
        ref=old.set_index('model').sort_index()
        for metric in ('Mean_RankIC','RankICIR','Top5_excess','Top10_excess'):
            np.testing.assert_allclose(actual[metric],ref[metric],rtol=1e-10,atol=1e-12,equal_nan=True)
        mse='Validation_rank_MSE' if year==2024 else 'rank_mse'
        np.testing.assert_allclose(actual.rank_mse,ref[mse],rtol=1e-10,atol=1e-12)


def run(source=SOURCE,out=OUTPUT):
    source,out=Path(source),Path(out)
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    frozen_path=ROUNDS/'experiment_config.json';frozen=json.loads(frozen_path.read_text())
    assert frozen['num_boost_round']==200 and frozen['early_stopping_rounds'] is None
    assert frozen['feature_sets']=={m:list(f) for m,f in FEATURES.items()}
    params=frozen['parameters'];assert params['seed']==42 and params['feature_fraction']==params['bagging_fraction']==1 and params['bagging_freq']==0
    assert frozen['target']==TARGET
    old_paths=[frozen_path,ROUNDS/'round_metrics.csv',DIAGNOSTICS/'validation_2024_predictions.csv',DIAGNOSTICS/'rank_decomposition_summary.csv',
               TEST/'sample_predictions.csv',TEST/'overall_metrics.csv',*[ROUNDS/x['model_path'] for x in frozen['model_files']]]
    for x in frozen['model_files']:assert hash_file(ROUNDS/x['model_path'])==x['model_sha256']
    old_hashes={str(p):hash_file(p) for p in old_paths}
    source_paths=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json']
    source_before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths}
    panel,pair24,sessions24=prepare_panel(source);check_previous(panel,INITIAL)
    train=panel[panel.safe_split.eq('train')].copy();val=panel[panel.safe_split.eq('validation')].copy()
    assert len(train)==31720 and len(val)==8871
    config={'version':'exposure_commodity_only_ablation','feature_sets':{m:list(f) for m,f in NEW_FEATURES.items()},'parameters':params,
            'target':TARGET,'num_boost_round':200,'early_stopping_rounds':None,'prediction_iteration':200,'original_experiment_sha256':hash_file(frozen_path),
            'source':str(source),'source_manifest_sha256':hash_file(source/'manifest.json'),'original_models':frozen['model_files']}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.commodity_only_',dir=out.parent) as temp:
        work=Path(temp);stage=work/'data';stage.mkdir()
        # Only training rows and allowed columns cross the worker boundary. Freeze new models before 2025 is read.
        train[['safe_split',TARGET,*NEW_FEATURES['M5']]].to_parquet(work/'train.parquet',index=False)
        (work/'train_config.json').write_text(json.dumps(config,indent=2))
        subprocess.run([sys.executable,'-m','data.commodity.exposure_commodity_only_worker',str(work/'train.parquet'),str(work/'train_config.json'),str(stage)],check=True)
        models=pd.read_csv(stage/'model_manifest.csv');assert len(models)==2 and models.num_trees.eq(200).all()
        config['model_files']=models.to_dict('records');config['library_version']=json.loads((stage/'library_version.json').read_text())['lightgbm_version']
        assert config['library_version']==frozen['library_version']
        for r in models.itertuples(index=False):assert hash_file(stage/r.model_path)==r.model_sha256
        (stage/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
        test,pair25,sessions25,anchors25=load_test(source);assert len(test)==8851
        samples=pd.concat([val,test],ignore_index=True);samples[META+list(NEW_FEATURES['M5'])].to_parquet(work/'evaluation.parquet',index=False)
        subprocess.run([sys.executable,'-m','data.commodity.exposure_lightgbm_test_worker',str(work/'evaluation.parquet'),str(stage/'experiment_config.json'),str(stage),str(work/'new_predictions.parquet')],check=True)
        new=pd.read_parquet(work/'new_predictions.parquet');verify_old(samples,new,tuple(NEW_FEATURES))
        old24=pd.read_csv(DIAGNOSTICS/'validation_2024_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
        old25=pd.read_csv(TEST/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
        verify_old(val,old24,ORIGINAL_MODELS);verify_old(test,old25,ORIGINAL_MODELS)
        old=pd.concat([old24,old25],ignore_index=True);predictions=old.merge(new[KEYS+['M4_score','M5_score']],on=KEYS,validate='one_to_one')
        assert len(predictions)==17722 and not predictions.duplicated(KEYS).any()
        daily_parts=[];summary_parts=[];comparisons=[];commodity_parts=[];commodity_day_parts=[];group_parts=[];decomp_parts=[];product_parts=[]
        for year,pairs,anchors in [(2024,pair24[pair24.safe_split.eq('validation')],fixed_dates(sessions24,'Validation')),(2025,pair25,anchors25)]:
            pred=predictions[predictions.prediction_date.dt.year.eq(year)].copy()
            daily,attr=evaluate_daily(pred,anchors,models=MODELS);daily=daily.merge(score_diagnostics(pred),on=['prediction_date','model'],validate='one_to_one')
            summary=summaries(daily,year);summary_parts.append(summary);daily_parts.append(daily.assign(year=year));comparisons.append(paired_comparisons(daily,summary,year))
            cd,cs=commodity_evaluation(pairs,pred,models=MODELS,comparisons=());commodity_parts.append(cs.assign(year=year));commodity_day_parts.append(cd.assign(year=year))
            stock,_,groups=group_configuration(pred,pairs,year,models=MODELS);group_parts.append(groups)
            assert stock.groupby(['prediction_date','group']).M4_score.nunique().eq(1).all()
            decomp=rank_decomposition(stock,year,models=MODELS);only=decomp[decomp.model.eq('M4')]
            assert only.within_RankIC_contribution.fillna(0).eq(0).all() and only.within_group_correlation.isna().all()
            decomp_parts.append(decomp)
            _,product=aggregate_attribution(attr[attr.model.isin(NEW_FEATURES)],pairs,pred.prediction_date.nunique())
            reference=summary[summary.sampling.eq('overlapping')].set_index('model').Top5_excess
            np.testing.assert_allclose(product.groupby('model').mean_daily_contribution.sum(),reference.reindex(NEW_FEATURES),atol=1e-12)
            product_parts.append(product.assign(year=year));print(f'EVALUATED all five models for {year}',flush=True)
        summary=pd.concat(summary_parts,ignore_index=True);daily=pd.concat(daily_parts,ignore_index=True);groups=pd.concat(group_parts,ignore_index=True);decomp=pd.concat(decomp_parts,ignore_index=True)
        decomp_summary=decomp.groupby(['year','model'],sort=True).agg(total_RankIC=('total_RankIC','mean'),between_RankIC_contribution=('between_RankIC_contribution','mean'),
             within_RankIC_contribution=('within_RankIC_contribution','mean'),between_group_correlation=('between_group_correlation','mean'),within_group_correlation=('within_group_correlation','mean'),valid_RankIC_dates=('total_RankIC','count')).reset_index()
        prior_decomp=pd.read_csv(DIAGNOSTICS/'rank_decomposition_summary.csv').set_index(['year','model']).sort_index();repeated=decomp_summary[decomp_summary.model.isin(ORIGINAL_MODELS)].set_index(['year','model']).sort_index()
        for c in ['total_RankIC','between_RankIC_contribution','within_RankIC_contribution','between_group_correlation','within_group_correlation']:
            np.testing.assert_allclose(repeated[c],prior_decomp[c],rtol=1e-10,atol=1e-12,equal_nan=True)
        check_old_metrics(summary,pd.read_csv(ROUNDS/'round_metrics.csv').query('iteration==200'),pd.read_csv(TEST/'overall_metrics.csv').query("sampling=='overlapping'"))
        commodity_config=[]
        products=pd.concat(product_parts,ignore_index=True)
        for row in products.itertuples(index=False):
            g=groups[(groups.year.eq(row.year))&groups.grouping.eq('commodity')&groups.group.eq(row.commodity_id)].iloc[0]
            np.testing.assert_allclose(row.top5_slot_share,g[f'{row.model}_top5_share'],atol=1e-12)
            commodity_config.append({'year':row.year,'model':row.model,'commodity':row.commodity_id,'pool_share':g.pool_share,'actual_mean_rank':g.mean_actual_rank,
                                     'predicted_mean_rank':g[f'{row.model}_mean_rank'],'Top5_slot_share':row.top5_slot_share,'Top5_excess_contribution':row.mean_daily_contribution})
        tables={'sample_predictions':predictions,'daily_evaluation':daily,'overall_metrics':summary,'paired_comparisons':pd.concat(comparisons,ignore_index=True),
                'commodity_rankic':pd.concat(commodity_parts,ignore_index=True),'commodity_daily_rankic':pd.concat(commodity_day_parts,ignore_index=True),
                'group_configuration_summary':groups,'rank_decomposition_daily':decomp,'rank_decomposition_summary':decomp_summary,
                'commodity_only_group_configuration':pd.DataFrame(commodity_config),'commodity_top5_contributions':products}
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        for p,h in old_hashes.items():assert hash_file(Path(p))==h
        assert source_before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths}
        audit={'passed':True,'new_models_trained':2,'trees_per_model':200,'original_models_reused':3,'training_samples':31720,'validation_2024_samples':8871,'test_2025_samples':8851,
               'identical_previous_keys_labels_features':True,'new_models_frozen_before_loading_2025':True,'old_results_reproduced':True,'old_decomposition_reproduced':True,
               'M4_within_mapping_combo_scores_constant':True,'M4_within_RankIC_contribution_zero':True,'M4_within_correlation_undefined':True,
               'source_metadata_unchanged':True,'original_artifact_hashes_unchanged':True,'2025_exploratory':True,'early_stopping':False}
        (stage/'experiment_audit.json').write_text(json.dumps(audit,indent=2)+'\n');stage.rename(out)
    print(summary[['year','sampling','model','Mean_RankIC','rank_mse','Top5_excess','Top10_excess','mean_unique_scores','mean_top5_nonzero_stocks']].to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    a=parser.parse_args();run(a.source,a.output)

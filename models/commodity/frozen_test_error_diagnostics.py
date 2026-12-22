"""Read-only error decomposition for frozen predictions compared with historical mean."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.commodity.horizon_ablation import sha

ROOT=Path('experiments/commodity_v2/final_frozen_test_2025')
KEYS=['commodity','trade_date','ticker']


def verify_identity(left,right):
    left=left.sort_values(KEYS).reset_index(drop=True)
    right=right.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[KEYS],right[KEYS],check_dtype=False)
    np.testing.assert_array_equal(left.label.to_numpy(np.float64),right.label.to_numpy(np.float64))
    return left,right


def decompose(frame,mu):
    y=frame.label.to_numpy(np.float64);p=frame.prediction.to_numpy(np.float64)
    assert len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all() and not frame.duplicated(KEYS).any()
    ym,pm=y.mean(),p.mean();vy=np.mean((y-ym)**2);vp=np.mean((p-pm)**2)
    ys,ps=np.sqrt(vy),np.sqrt(vp);cov=np.mean((p-pm)*(y-ym))
    corr=cov/(ys*ps) if ys*ps>0 else np.nan
    err=p-y;mse=np.mean(err**2);base=np.mean((mu-y)**2);bias=pm-ym
    reconstructed=bias**2+vp+vy-2*cov
    d=p-mu;z=y-mu;amplitude=np.mean(d**2);cross=2*np.mean(d*z);gap=amplitude-cross
    mean_gap=bias**2-(mu-ym)**2;variation_gap=vp-2*cov
    mean_term=(pm-mu)**2;mean_cross=2*(pm-mu)*(ym-mu)
    np.testing.assert_allclose([reconstructed,gap,mean_gap+variation_gap,mean_term+vp,mean_cross+2*cov],
        [mse,mse-base,mse-base,amplitude,cross],rtol=1e-12,atol=1e-14)
    rows=frame[['trade_date','label','prediction']].copy()
    daily=rows.groupby('trade_date').agg(n=('label','size'),true_industry=('label','mean'),pred_industry=('prediction','mean'))
    assert daily.n.sum()==len(y)
    joined=rows.join(daily[['true_industry','pred_industry']],on='trade_date',validate='many_to_one')
    yi=joined.true_industry.to_numpy(np.float64);pi=joined.pred_industry.to_numpy(np.float64)
    yr=y-yi;pr=p-pi
    industry_model=np.average((daily.pred_industry-daily.true_industry)**2,weights=daily.n)
    industry_base=np.average((mu-daily.true_industry)**2,weights=daily.n)
    relative_model=np.mean((pr-yr)**2);relative_base=np.mean(yr**2)
    ind_gap=industry_model-industry_base;rel_gap=relative_model-relative_base
    np.testing.assert_allclose([industry_model+relative_model,industry_base+relative_base,ind_gap+rel_gap],[mse,base,gap],rtol=1e-12,atol=1e-14)
    distribution={'samples':len(y),'prediction_dates':len(daily),'train_label_mean':mu,'true_mean':ym,'true_std':ys,
        'prediction_mean':pm,'prediction_std':ps,'pooled_pearson':corr,'prediction_true_std_ratio':ps/ys if ys else np.nan}
    mse_components={'mean_bias':bias,'mean_bias_squared':bias**2,'prediction_variance':vp,'true_variance':vy,
        'covariance':cov,'minus_2_covariance':-2*cov,'model_mse':mse,'reconstructed_mse':reconstructed,'mse_identity_residual':reconstructed-mse}
    historical={'model_mse':mse,'historical_mean_mse':base,'oos_r2':1-mse/base,'pred_minus_train_mean_avg':pm-mu,
        'true_minus_train_mean_avg':ym-mu,'E_d_squared':amplitude,'two_E_dz':cross,'excess_mse':gap,
        'model_minus_historical_mse':mse-base,'excess_mse_identity_residual':gap-(mse-base),
        'E_d_squared_mean_component':mean_term,'E_d_squared_variance_component':vp,'two_E_dz_mean_component':mean_cross,
        'two_E_dz_covariance_component':2*cov,'mean_bias_gap_vs_historical':mean_gap,'variance_covariance_gap_vs_historical':variation_gap}
    industry={'model_mse':mse,'historical_mean_mse':base,'model_industry_mse':industry_model,'model_relative_mse':relative_model,
        'historical_industry_mse':industry_base,'historical_relative_mse':relative_base,'industry_excess_mse':ind_gap,
        'relative_excess_mse':rel_gap,'total_excess_mse':gap,'model_decomposition_residual':industry_model+relative_model-mse,
        'historical_decomposition_residual':industry_base+relative_base-base,'excess_decomposition_residual':ind_gap+rel_gap-gap}
    return distribution,mse_components,historical,industry


def run(root):
    config_path=root/'frozen_model_config.json';frozen=json.loads(config_path.read_text())
    final_path=root/'final_test_predictions.parquet';m5_path=root/'m5_baseline_test_predictions.parquet'
    files=[config_path,final_path,m5_path,root/'table2_test_metrics.csv',root/'m5_baseline_test_metrics.csv',root/'evaluation_audit.json']
    files.extend(Path(spec['validation_prediction_dir'])/'validation_best_predictions.parquet' for e in frozen['models'] for spec in (e['final'],e['baseline']) if spec)
    before={str(p):sha(p) for p in files}
    audit=json.loads((root/'evaluation_audit.json').read_text());assert before[str(config_path)]==audit['frozen_config_sha256']
    assert all(sha(Path(spec['checkpoint']))==spec['checkpoint_sha256'] for e in frozen['models'] for spec in (e['final'],e['baseline']) if spec)
    final_test=pd.read_parquet(final_path);m5_test=pd.read_parquet(m5_path)
    output={name:[] for name in ('distribution','mse_decomposition','historical_mean_gap','industry_relative')}
    for entry in frozen['models']:
        c=entry['commodity'];final=entry['final'];base=entry['baseline'] or final
        assert final['train_label_mean']==base['train_label_mean']
        mu=final['train_label_mean']
        vf=pd.read_parquet(Path(final['validation_prediction_dir'])/'validation_best_predictions.parquet')
        vb=pd.read_parquet(Path(base['validation_prediction_dir'])/'validation_best_predictions.parquet')
        tf=final_test[final_test.commodity.eq(c)]
        tb=m5_test[m5_test.commodity.eq(c)] if entry['baseline'] else tf
        for year,base_frame,final_frame in [(2024,vb,vf),(2025,tb,tf)]:
            base_frame,final_frame=verify_identity(base_frame,final_frame)
            assert pd.to_datetime(base_frame.trade_date).dt.year.eq(year).all()
            for role,spec,frame in [('M5',base,base_frame),('Final',final,final_frame)]:
                metadata={'year':year,'commodity':c,'role':role,'model':spec['model'],'lookback':spec['commodity_lookback'],
                    'checkpoint_sha256':spec['checkpoint_sha256'],'same_as_M5':final['model']=='M5'}
                rows=decompose(frame,mu)
                recorded=spec['validation_metrics']['MSE'] if year==2024 else None
                if year==2025:
                    path=root/('m5_baseline_test_metrics.csv' if role=='M5' and entry['baseline'] else 'table2_test_metrics.csv')
                    recorded=float(pd.read_csv(path).set_index('Commodity').loc[c,'MSE'])
                np.testing.assert_allclose(rows[1]['model_mse'],recorded,rtol=1e-10,atol=1e-13)
                for key,metrics in zip(output,rows):output[key].append(metadata|metrics)
    out=root/'error_diagnostics';out.mkdir(exist_ok=True)
    tables={name:pd.DataFrame(rows) for name,rows in output.items()}
    for name,table in tables.items():
        assert len(table)==32 and not table.duplicated(['year','commodity','role']).any()
        table.to_csv(out/f'{name}.csv',index=False)
        for year,g in table.groupby('year'):g.to_csv(out/f'{year}_{name}.csv',index=False)
    key_columns=['year','commodity','role','model','lookback','same_as_M5','checkpoint_sha256']
    combined=tables['distribution']
    for table in [tables['mse_decomposition'],tables['historical_mean_gap'],tables['industry_relative']]:
        cols=[col for col in table if col not in combined.columns or col in key_columns]
        combined=combined.merge(table[cols],on=key_columns,validate='one_to_one')
    combined.to_csv(out/'all_diagnostics.csv',index=False)
    numeric=[c for c in combined.select_dtypes(include='number') if c not in ('year','lookback')]
    combined.groupby(['year','role'])[numeric].mean().reset_index().to_csv(out/'equal_weight_summary.csv',index=False)
    assert before=={str(p):sha(p) for p in files}
    print('32 commodity-period-role rows; all decompositions and source hashes verified.',flush=True)
    for key,table in tables.items():
        residual=[c for c in table if 'residual' in c]
        if residual:print(key,'max absolute residual',table[residual].abs().to_numpy().max())
    print(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    run(parser.parse_args().root)

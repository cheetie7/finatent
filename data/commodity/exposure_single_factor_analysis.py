"""Validation-only descriptive single-factor research for the exposure V1 panel."""
import argparse
import json
import math
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.commodity.exposure_factors import (OUTPUT as SOURCE, ALL_FACTORS, NEW_FACTORS,
    MARKET_FACTORS, EXPOSURE_FACTORS, FACTOR_COLUMNS, FEATURE_COLUMNS, CALENDAR)

OUTPUT = Path('experiments/commodity_v2/exposure_single_factor_v1')
PERIODS = {'Discovery':'train','Validation':'validation'}
KEYS = ['stock_id','prediction_date']
HORIZON = 60
LAG = HORIZON-1
MIN_STOCKS = 20
MIN_COMMODITY_STOCKS = 5
MOMENTUM = 'stock_mom_20_diagnostic'
GROUPS = ['Q1','Q2','Q3','Q4','Q5']


def load_research(source):
    """Filter at the Parquet reader; the 2025 target rows are never returned."""
    filters = [('safe_split','in',['train','validation']),('prediction_date','>=',pd.Timestamp('2021-01-01')),
               ('prediction_date','<',pd.Timestamp('2025-01-01')),('label_end_date','<',pd.Timestamp('2025-01-01')),
               ('commodity_count','>',0),('stock_active','=',True)]
    columns = KEYS+['safe_split','label_end_date','forward_return_60','commodity_count','stock_active']+list(ALL_FACTORS)
    panel = pd.read_parquet(source/'stock_factors.parquet',columns=columns,filters=filters)
    assert not panel.duplicated(KEYS).any() and panel.stock_id.nunique()==49
    assert panel.stock_active.all() and panel.commodity_count.gt(0).all() and np.isfinite(panel.forward_return_60).all()
    assert set(panel.safe_split)==set(PERIODS.values())
    assert panel.prediction_date.between('2021-01-01','2024-12-31').all()
    assert panel.label_end_date.between('2021-01-01','2024-12-31').all()
    for period,split in PERIODS.items():
        sub=panel[panel.safe_split.eq(split)]
        low,high=('2021-01-01','2023-12-31') if period=='Discovery' else ('2024-01-01','2024-12-31')
        assert sub.prediction_date.between(low,high).all() and sub.label_end_date.between(low,high).all()
    assert not np.isinf(panel[list(ALL_FACTORS)].to_numpy(float)).any()
    # Pair file has no targets; join only the filtered, unique stock/date target keys.
    pair=pd.read_parquet(source/'stock_commodity_factors.parquet',columns=KEYS+['commodity_id',MOMENTUM]+list(EXPOSURE_FACTORS),
                         filters=[('prediction_date','>=',pd.Timestamp('2021-01-01')),('prediction_date','<',pd.Timestamp('2025-01-01'))])
    assert not pair.duplicated(KEYS+['commodity_id']).any()
    pair=pair.merge(panel[KEYS+['safe_split','forward_return_60','label_end_date','commodity_count']],on=KEYS,how='inner',validate='many_to_one')
    assert pair.groupby(KEYS).size().eq(pair.groupby(KEYS).commodity_count.first()).all()
    assert pair.commodity_id.nunique()==8 and pair.stock_id.nunique()==49
    diagnostic=pair[KEYS+[MOMENTUM]].drop_duplicates()
    assert not diagnostic.duplicated(KEYS).any()
    panel=panel.merge(diagnostic,on=KEYS,how='left',validate='one_to_one')
    assert len(panel)==len(diagnostic)
    calendar=pd.read_parquet(CALENDAR,columns=['trade_date','is_open'],filters=[('trade_date','>=',date(2021,1,1)),('trade_date','<',date(2025,1,1))])
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,'trade_date']).sort_values().unique()).as_unit('ns')
    assert (sessions.get_indexer(panel.label_end_date)-sessions.get_indexer(panel.prediction_date)==HORIZON).all()
    panel=panel.sort_values(KEYS).reset_index(drop=True)
    pair=pair.sort_values(['commodity_id']+KEYS).reset_index(drop=True)
    return panel,pair,sessions


def fixed_dates(sessions, period):
    start,end=('2021-01-01','2023-12-31') if period=='Discovery' else ('2024-01-01','2024-12-31')
    subset=sessions[(sessions>=start)&(sessions<=end)]
    # Keep only anchors whose full return window is inside this period. Do not move a date when a factor is missing.
    return subset[:max(0,len(subset)-HORIZON):HORIZON]


def correlation(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    xc=x-x.mean();yc=y-y.mean()
    return float(np.clip(np.dot(xc,yc)/np.sqrt(np.dot(xc,xc)*np.dot(yc,yc)),-1,1))


def cross_section(group,factor,minimum):
    x=group[factor].to_numpy(float);y=group.forward_return_60.to_numpy(float)
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid]
    row={'valid_stocks':len(x),'unique_factor_values':len(np.unique(x)),'IC':np.nan,'RankIC':np.nan}
    if len(x)<minimum:row['ic_status']='insufficient_stocks'
    elif np.ptp(x)==0:row['ic_status']='constant_factor'
    elif np.ptp(y)==0:row['ic_status']='constant_target'
    else:
        row.update(IC=correlation(x,y),RankIC=correlation(pd.Series(x).rank(method='average'),pd.Series(y).rank(method='average')),ic_status='ok')
    return row,x,y


def quintiles(x,y,minimum):
    row={**{g:np.nan for g in GROUPS},**{g+'_stocks':0 for g in GROUPS},'Q5_minus_Q1':np.nan,'group_status':'ok'}
    if len(x)<minimum:row['group_status']='insufficient_stocks';return row
    if len(np.unique(x))<5:row['group_status']='fewer_than_five_unique_values';return row
    # Standard empirical quantile edges. Ties remain in one bucket; empty/collapsed bins are invalid.
    bucket=pd.qcut(x,5,labels=False,duplicates='drop')
    if len(np.unique(bucket))!=5 or np.isnan(bucket).any():
        row['group_status']='collapsed_or_empty_quantile_bins';return row
    assert pd.DataFrame({'x':x,'bucket':bucket}).groupby('x').bucket.nunique().le(1).all()
    for i,g in enumerate(GROUPS):
        mask=bucket==i;row[g]=float(np.mean(y[mask]));row[g+'_stocks']=int(mask.sum())
    row['Q5_minus_Q1']=row['Q5']-row['Q1']
    return row


def daily_main(panel, anchors):
    daily=[];groups=[]
    for (split,day),g in panel.groupby(['safe_split','prediction_date'],sort=True):
        period='Discovery' if split=='train' else 'Validation'
        info={'period':period,'prediction_date':day,'year':day.year,'nonoverlap':day in anchors[period],'pool_stocks':len(g)}
        for factor in ALL_FACTORS:
            row,x,y=cross_section(g,factor,MIN_STOCKS)
            daily.append(info|{'factor':factor}|row)
            groups.append(info|{'factor':factor,'valid_stocks':len(x),'unique_factor_values':row['unique_factor_values']}|quintiles(x,y,MIN_STOCKS))
    return pd.DataFrame(daily),pd.DataFrame(groups)


def nw_hac(values, dates, sessions, lag=LAG):
    """Intercept-only Newey-West, preserving actual trading-session distance for missing days."""
    x=np.asarray(values,float); dates=pd.DatetimeIndex(dates)
    valid=np.isfinite(x);x=x[valid];dates=dates[valid];n=len(x)
    no={'NW_SE':np.nan,'NW_t':np.nan,'NW_p':np.nan,'HAC_status':'insufficient_dates'}
    if n<=lag:return no
    positions=sessions.get_indexer(dates)
    assert (positions>=0).all() and len(np.unique(positions))==n
    if positions.max()-positions.min()<lag:return no
    residual=np.zeros(positions.max()-positions.min()+1)
    residual[positions-positions.min()]=x-x.mean()
    omega=float(np.dot(residual,residual))
    for k in range(1,lag+1):
        omega+=2*(1-k/(lag+1))*float(np.dot(residual[k:],residual[:-k]))
    if omega<=0:return no|{'HAC_status':'zero_or_nonpositive_long_run_variance'}
    se=math.sqrt(omega)/n;t=float(x.mean()/se);p=math.erfc(abs(t)/math.sqrt(2))
    return {'NW_SE':se,'NW_t':t,'NW_p':p,'HAC_status':'limited_overlap_blocks' if n<5*(lag+1) else 'ok'}


def bh_fdr(p):
    """Benjamini-Hochberg, excluding undefined tests and returning missing p unchanged."""
    p=np.asarray(p,float);result=np.full(len(p),np.nan)
    valid=np.flatnonzero(np.isfinite(p))
    order=valid[np.argsort(p[valid],kind='stable')];m=len(order)
    if m:
        adjusted=p[order]*m/np.arange(1,m+1)
        result[order]=np.minimum(1,np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def summarize_ic(g,sessions,hac=True):
    valid=g[g.RankIC.notna()];n=len(valid);mean=valid.RankIC.mean();std=valid.RankIC.std(ddof=1)
    row={'Mean_IC':valid.IC.mean(),'Mean_RankIC':mean,'RankIC_std':std,'RankICIR':mean/std if pd.notna(std) and std>1e-12 else np.nan,
         'RankIC_positive_rate':valid.RankIC.gt(0).mean() if n else np.nan,'valid_dates':n,'total_dates':len(g),
         'mean_valid_stocks':valid.valid_stocks.mean(), 'insufficient_stock_dates':int(g.ic_status.eq('insufficient_stocks').sum()),
         'constant_factor_dates':int(g.ic_status.eq('constant_factor').sum()),'constant_target_dates':int(g.ic_status.eq('constant_target').sum()),
         'status':'ok' if n else 'sample_insufficient_or_constant'}
    if hac:row.update(nw_hac(g.RankIC,g.prediction_date,sessions))
    return row


def ic_tables(daily,sessions,keys=('period','factor')):
    result=[]
    for sample,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for key,g in frame.groupby(list(keys),sort=False):
            row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
            result.append(row|{'sampling':sample}|summarize_ic(g,sessions,hac=sample=='overlapping'))
    return pd.DataFrame(result)


def group_summary(daily):
    rows=[]
    for sampling,frame in [('overlapping',daily),('nonoverlapping',daily[daily.nonoverlap])]:
        for (period,factor),g in frame.groupby(['period','factor'],sort=False):
            valid=g[g.group_status.eq('ok')];means=valid[GROUPS].mean();n=len(valid)
            diffs=np.diff(means.to_numpy())
            if not n:direction='unavailable'
            elif np.all(diffs>=0) and np.any(diffs>0):direction='increasing'
            elif np.all(diffs<=0) and np.any(diffs<0):direction='decreasing'
            elif np.all(diffs==0):direction='flat'
            else:direction='mixed'
            daily_diff=np.diff(valid[GROUPS].to_numpy(),axis=1)
            row={'period':period,'factor':factor,'sampling':sampling,'valid_group_dates':n,'total_dates':len(g),
                 **means.to_dict(),'Q5_minus_Q1':valid.Q5_minus_Q1.mean(),'monotonicity':direction,
                 'quintile_order_spearman':correlation(np.arange(1,6),pd.Series(means.to_numpy()).rank()) if n else np.nan,
                 'daily_increasing_rate':float(np.mean(np.all(daily_diff>=0,axis=1))) if n else np.nan,
                 'daily_decreasing_rate':float(np.mean(np.all(daily_diff<=0,axis=1))) if n else np.nan,
                 **{f'{q}_mean_stocks':valid[f'{q}_stocks'].mean() for q in GROUPS},
                 'insufficient_stock_dates':int(g.group_status.eq('insufficient_stocks').sum()),
                 'fewer_than_five_unique_values_dates':int(g.group_status.eq('fewer_than_five_unique_values').sum()),
                 'collapsed_or_empty_quantile_dates':int(g.group_status.eq('collapsed_or_empty_quantile_bins').sum())}
            rows.append(row)
    return pd.DataFrame(rows)


def daily_commodity(pair,anchors,panel):
    rows=[]
    # Include every primary evaluation date, so groups with 0–4 eligible stocks are explicitly missing.
    date_period=panel[['safe_split','prediction_date']].drop_duplicates().sort_values('prediction_date')
    for commodity, own in pair.groupby('commodity_id',sort=True):
        by_date={day:group for day,group in own.groupby('prediction_date')}
        empty=own.iloc[:0]
        for entry in date_period.itertuples(index=False):
            day=entry.prediction_date;period='Discovery' if entry.safe_split=='train' else 'Validation'
            g=by_date.get(day,empty)
            for factor in EXPOSURE_FACTORS:
                result,_,_=cross_section(g,factor,MIN_COMMODITY_STOCKS)
                rows.append({'period':period,'commodity':commodity,'prediction_date':day,'factor':factor,'nonoverlap':day in anchors[period]}|result)
    return pd.DataFrame(rows)


def annual_stability(daily,sessions,summary):
    years=daily.groupby(['factor','year']).RankIC.mean().unstack()
    years=years.reindex(index=ALL_FACTORS,columns=[2021,2022,2023,2024]);years.columns=years.columns.astype(str)
    for period in PERIODS:
        values=summary[(summary.period.eq(period))&summary.sampling.eq('overlapping')].set_index('factor').Mean_RankIC
        years[f'{period}_Mean_RankIC']=values
    signs=np.sign(years[['2021','2022','2023','2024']].to_numpy())
    years['same_annual_sign_all_four']=(np.all(signs==signs[:,0,None],axis=1)&np.isfinite(signs).all(axis=1)&(signs[:,0]!=0))
    years['annual_adjacent_sign_flips']=np.sum(signs[:,:-1]*signs[:,1:]<0,axis=1)
    annual=years[['2021','2022','2023','2024']].to_numpy()
    # Descriptive flag only: adjacent opposite-signed annual means each at least 0.05 in magnitude.
    years['substantial_adjacent_flips']=np.sum((annual[:,:-1]*annual[:,1:]<0)&(np.abs(annual[:,:-1])>=.05)&(np.abs(annual[:,1:])>=.05),axis=1)
    d,v=years.Discovery_Mean_RankIC,years.Validation_Mean_RankIC
    years['discovery_validation_same_sign']=(d*v>0)
    for y in range(2021,2025):years[f'{y}_valid_dates']=daily[daily.year.eq(y)].groupby('factor').RankIC.count()
    return years.reset_index(names='factor')


def daily_factor_correlations(panel):
    columns=list(ALL_FACTORS)+[MOMENTUM]; i,j=np.triu_indices(len(columns),1)
    rows=[]
    for (split,day),g in panel.groupby(['safe_split','prediction_date'],sort=True):
        period='Discovery' if split=='train' else 'Validation'
        x=g[columns].astype(float); valid=np.isfinite(x.to_numpy()).astype(np.int16)
        counts=valid.T@valid
        corr=x.corr(method='spearman',min_periods=MIN_STOCKS).to_numpy()
        finite=np.isfinite(corr[i,j]);assert (counts[i,j][finite]>=MIN_STOCKS).all()
        rows.append(pd.DataFrame({'period':period,'prediction_date':day,'factor_1':np.array(columns)[i],'factor_2':np.array(columns)[j],
                                  'valid_stocks':counts[i,j],'Spearman':corr[i,j]}))
    return pd.concat(rows,ignore_index=True)


def summarize_correlations(daily):
    data=daily.copy();data['effective_stocks']=data.valid_stocks.where(data.Spearman.notna())
    summary=data.groupby(['period','factor_1','factor_2'],sort=False).agg(mean_spearman=('Spearman','mean'),valid_dates=('Spearman','count'),
                        total_dates=('Spearman','size'),mean_valid_stocks=('effective_stocks','mean')).reset_index()
    return summary


def matrices(correlations,out):
    for period in PERIODS:
        part=correlations[correlations.period.eq(period)&correlations.factor_2.ne(MOMENTUM)]
        mat=pd.DataFrame(np.nan,index=ALL_FACTORS,columns=ALL_FACTORS)
        for r in part.itertuples(index=False):mat.loc[r.factor_1,r.factor_2]=mat.loc[r.factor_2,r.factor_1]=r.mean_spearman
        for factor in ALL_FACTORS:mat.loc[factor,factor]=1.
        mat.to_csv(out/f'factor_correlation_matrix_{period.lower()}.csv')


def run(source=SOURCE,out=OUTPUT):
    source,out=Path(source),Path(out)
    if out.exists():raise FileExistsError(f'Existing output: {out}')
    paths=[source/'stock_factors.parquet',source/'stock_commodity_factors.parquet',source/'manifest.json']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    panel,pair,sessions=load_research(source)
    anchors={p:fixed_dates(sessions,p) for p in PERIODS}
    for period,dates in anchors.items():
        assert (np.diff(sessions.get_indexer(dates))==HORIZON).all()
        assert set(dates)<=set(panel.loc[panel.safe_split.eq(PERIODS[period]),'prediction_date'])
    print(f'Eligible: {len(panel):,} unique stock/date rows, {len(pair):,} stock/commodity/date rows; {len(anchors["Discovery"])}/{len(anchors["Validation"])} fixed nonoverlap dates.',flush=True)
    daily,groups=daily_main(panel,anchors)
    summary=ic_tables(daily,sessions)
    summary['BH_FDR_p']=np.nan
    for period in PERIODS:
        sel=summary.period.eq(period)&summary.sampling.eq('overlapping')
        assert sel.sum()==28
        summary.loc[sel,'BH_FDR_p']=bh_fdr(summary.loc[sel,'NW_p'])
    annual=annual_stability(daily,sessions,summary)
    quintile=group_summary(groups)
    print('Primary IC, annual stability, tied quintiles and HAC complete.',flush=True)
    commodity_daily=daily_commodity(pair,anchors,panel)
    commodity=ic_tables(commodity_daily,sessions,keys=('period','commodity','factor'))
    print('Product-specific exposure tests complete.',flush=True)
    corr_daily=daily_factor_correlations(panel)
    corr=summarize_correlations(corr_daily)
    assert corr.mean_spearman.dropna().between(-1,1).all()
    high=corr[corr.factor_2.ne(MOMENTUM)&corr.mean_spearman.abs().gt(.8)].sort_values(['period','mean_spearman'],ascending=[True,False])
    quant=corr[(corr.factor_1.isin(FACTOR_COLUMNS)&corr.factor_2.isin(NEW_FACTORS))|(corr.factor_2.isin(FACTOR_COLUMNS)&corr.factor_1.isin(NEW_FACTORS))]
    state_exposure=corr[corr.factor_1.isin(MARKET_FACTORS)&corr.factor_2.isin(EXPOSURE_FACTORS)]
    diagnostic=corr[(corr.factor_1.eq('commodity_stock_deviation')&corr.factor_2.eq(MOMENTUM))]
    sizes=panel.groupby('safe_split').agg(samples=('stock_id','size'),stocks=('stock_id','nunique'),dates=('prediction_date','nunique'),first_date=('prediction_date','min'),last_date=('prediction_date','max'),max_label_end=('label_end_date','max')).reset_index()
    stock_year=panel.assign(year=panel.prediction_date.dt.year).groupby('year').agg(samples=('stock_id','size'),stocks=('stock_id','nunique'),dates=('prediction_date','nunique')).reset_index()
    assert len(daily)==28*panel.prediction_date.nunique() and len(groups)==len(daily)
    assert daily.loc[daily.RankIC.notna(),'valid_stocks'].ge(MIN_STOCKS).all()
    assert commodity_daily.loc[commodity_daily.RankIC.notna(),'valid_stocks'].ge(MIN_COMMODITY_STOCKS).all()
    assert daily.RankIC.dropna().between(-1,1).all()
    assert set(summary.factor)==set(ALL_FACTORS)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.single_factor_',dir=out.parent) as temp:
        stage=Path(temp)/'data';stage.mkdir()
        tables={'daily_ic':daily,'factor_ic_summary':summary,'annual_rankic':annual,'daily_quintiles':groups,'quintile_summary':quintile,
                'commodity_daily_ic':commodity_daily,'commodity_ic_summary':commodity,'daily_factor_correlations':corr_daily,
                'factor_correlation_summary':corr,'high_correlation_pairs':high,'new_vs_quantitative_correlations':quant,
                'exposure_vs_commodity_state_correlations':state_exposure,'stock_deviation_momentum_correlation':diagnostic,
                'research_sample_counts':sizes,'research_year_counts':stock_year}
        for name,table in tables.items():table.to_csv(stage/f'{name}.csv',index=False)
        for period in PERIODS:
            for kind,data in [('rankic','Mean_RankIC'),('rankicir','RankICIR')]:
                g=commodity[commodity.period.eq(period)&commodity.sampling.eq('overlapping')]
                g.pivot(index='commodity',columns='factor',values=data).reindex(columns=EXPOSURE_FACTORS).to_csv(stage/f'commodity_{kind}_{period.lower()}.csv')
        matrices(corr,stage)
        metadata={'passed':True,'source':str(source),'factors':list(ALL_FACTORS),'prediction_horizon':HORIZON,'stock_count':49,'stock_date_samples':len(panel),
                  'stock_commodity_date_samples':len(pair),'duplicate_stock_date_keys':0,'analysis_years':[2021,2022,2023,2024],
                  'source_metadata_unchanged':True,'2025_labels_loaded':False,'min_stocks':MIN_STOCKS,'min_commodity_stocks':MIN_COMMODITY_STOCKS,
                  'nw_lag':LAG,'hac_calendar_gaps_preserved':True,'hac_p_value':'two-sided asymptotic normal; BH-FDR separately by period for 28 factors',
                  'fdr_family_valid_counts':{period:int(summary.loc[summary.period.eq(period)&summary.sampling.eq('overlapping'),'NW_p'].notna().sum()) for period in PERIODS},
                  'nonoverlap_dates':{p:[str(d.date()) for d in dates] for p,dates in anchors.items()},'nonoverlap_selection':'first market session of each period, every 60 actual market sessions, within split label boundary',
                  'quintile_policy':'empirical qcut with no ties split, exactly 5 nonempty bins; daily groups equal weighted by stock, then date equal weighting',
                  'correlation_policy':'pairwise complete daily Spearman, min 20 stocks, equal weight by valid date; diagnostic stock momentum from exposure V1 pair table',
                  'mapping_limitation':'fixed historical research mapping, not independently PIT verified; prior commodity availability provenance limitations remain'}
        (stage/'analysis_audit.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        stage.rename(out)
    print(f'Wrote all descriptive results to {out}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();run(args.source,args.output)

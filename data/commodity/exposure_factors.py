"""Construct raw commodity-risk-exposure factors on a stock/date research panel."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import combinations

import numpy as np
import pandas as pd

from data.commodity.build_fundamental_v2_dataset import hash_file
from data.commodity.factor_v2 import FACTOR_COLUMNS, FACTOR_SPECS
from data.commodity.fundamental_v2_dataset import (
    FEATURE_COLUMNS, RAW_FIELDS, build_fundamental_windows, date_code)

ROOT = Path('data/commodity')
OUTPUT = ROOT / 'exposure_factor_v1'
CALENDAR = Path('data/normalized/pilot_2019_2025/trading_calendar.parquet')
POOL = ROOT / 'stock_pool.parquet'
MAPPING = ROOT / 'commodity_stock_mapping_initial.parquet'
BARS = ROOT / 'stock_inputs/stock_daily_bar.parquet'
ADJUST = ROOT / 'stock_inputs/stock_adjust_factor.parquet'
FACTOR = ROOT / 'factor_v2/factor_features_v2.parquet'
PIT = ROOT / 'fundamental_v2/fundamental_v2_pit_fields.parquet'
RETURNS = ROOT / 'issue_resolution/continuous_returns.parquet'
SPOT_PATHS = {c: ROOT / 'prices' / f'{c}.parquet' for c in ('brent', 'natural_gas')}
REFERENCE_LABELS = ROOT / 'fundamental_v2/dataset/labels.parquet'
REFERENCE_ANCHORS = ROOT / 'fundamental_v2/dataset/fundamental_anchors.parquet'
REFERENCE_WINDOWS = ROOT / 'fundamental_v2/dataset/fundamental_windows.npz'
MARKET_FACTORS = ('commodity_mom_5', 'commodity_mom_20', 'commodity_mom_60', 'commodity_vol_20', 'commodity_bias_20')
EXPOSURE_FACTORS = ('commodity_beta_120', 'commodity_corr_60', 'commodity_beta_change',
                    'commodity_exposure_momentum', 'commodity_stock_deviation')
NEW_FACTORS = MARKET_FACTORS + EXPOSURE_FACTORS
ALL_FACTORS = tuple(FACTOR_COLUMNS) + tuple(FEATURE_COLUMNS) + NEW_FACTORS
KEYS = ['stock_id', 'prediction_date']
PAIR_KEYS = ['stock_id', 'commodity_id', 'prediction_date']
VARIANCE_FLOOR = 1e-12
START = pd.Timestamp('2021-01-01')
END = pd.Timestamp('2025-12-31')


def read_inputs():
    calendar = pd.read_parquet(CALENDAR)
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open, 'trade_date']).sort_values().unique())
    sessions = sessions[(sessions >= '2019-12-01') & (sessions <= END)].as_unit('ns')
    pool = pd.read_parquet(POOL)
    mapping = pd.read_parquet(MAPPING)
    bars = pd.read_parquet(BARS)
    adjustment = pd.read_parquet(ADJUST)
    factor = pd.read_parquet(FACTOR)
    events = pd.read_parquet(PIT).sort_values(['ticker', 'report_period', 'field', 'announcement_date', 'version_id']).reset_index(drop=True)
    for table, columns in ((pool, ['list_date', 'delist_date']),
                           (mapping, ['valid_from', 'valid_to', 'evidence_available_date']),
                           (bars, ['trade_date']), (adjustment, ['effective_date']), (factor, ['trade_date']),
                           (events, ['report_period', 'available_from', 'announcement_date'])):
        for col in columns:
            table[col] = pd.to_datetime(table[col]).astype('datetime64[ns]')
    assert pool.ticker.is_unique and len(pool) == 66
    assert not mapping.duplicated(['ticker', 'commodity']).any() and set(mapping.ticker) <= set(pool.ticker)
    assert mapping.commodity.nunique() == 8
    assert not bars.duplicated(['ticker', 'trade_date']).any()
    assert not adjustment.duplicated(['ticker', 'effective_date']).any()
    assert not factor.duplicated(['ticker', 'trade_date']).any()
    assert events.value.notna().equals(events.verification_status.eq('verified'))
    assert (events.available_from > events.announcement_date).all()
    assert set(events.field) == set(RAW_FIELDS)
    return sessions, pool, mapping, bars, adjustment, factor, events


def stock_history(bars, adjustment, sessions):
    """Use exactly the existing backward-adjusted close convention; no price fill."""
    bar = bars.set_index('trade_date').reindex(sessions)
    factors = adjustment.sort_values('effective_date').set_index('effective_date').backward_factor
    adj = pd.to_numeric(factors).reindex(sessions, method='ffill')
    price = pd.to_numeric(bar.close, errors='coerce') * adj
    active = bar.trade_status.eq(1).fillna(False) & price.gt(0) & np.isfinite(price)
    price = price.where(active).astype(float)
    return pd.DataFrame({'adjusted_close': price, 'active': active,
                         'stock_return': price.pct_change(fill_method=None),
                         'stock_mom_20': price.div(price.shift(20))-1}, index=sessions)


def continuous_price(returns):
    """Start each uninterrupted return chain at 1; a missing return breaks the chain."""
    returns = returns.astype(float).where(lambda x: np.isfinite(x) & x.gt(-1))
    segment = returns.isna().cumsum()
    # Seed only; missing return remains NaN in the return column and never enters volatility or beta.
    price = (1 + returns).fillna(1).groupby(segment).cumprod()
    return price, segment


def native_market(table, kind):
    """Compute on real native observations, then separately align features to A-share dates."""
    data = table.copy().sort_values('trade_date').reset_index(drop=True)
    data['trade_date'] = pd.to_datetime(data.trade_date).astype('datetime64[ns]')
    assert data.trade_date.is_unique and data.trade_date.is_monotonic_increasing
    if kind == 'futures':
        data['return_1d'] = pd.to_numeric(data.return_1d, errors='coerce').astype(float)
        data['previous_source_date'] = pd.to_datetime(data.previous_date).astype('datetime64[ns]')
        data['price_index'], segment = continuous_price(data.return_1d)
        data['known_date'] = data.trade_date
        data['return_known_date'] = data.trade_date
    else:
        price = pd.to_numeric(data.raw_price, errors='coerce').astype(float)
        data['price_index'] = price.where(price.gt(0) & np.isfinite(price))
        data['return_1d'] = data.price_index.pct_change(fill_method=None)
        data['previous_source_date'] = data.trade_date.shift(1)
        data['known_date'] = pd.concat([pd.to_datetime(data.available_from).astype('datetime64[ns]'), data.trade_date], axis=1).max(axis=1, skipna=False)
        data['return_known_date'] = pd.concat([data.known_date, data.known_date.shift(1)], axis=1).max(axis=1, skipna=False)
        segment = data.price_index.isna().cumsum()
    data['return_1d'] = data.return_1d.where(np.isfinite(data.return_1d) & data.return_1d.gt(-1))
    for window in (5, 20, 60):
        data[f'commodity_mom_{window}'] = data.price_index.div(data.price_index.groupby(segment).shift(window))-1
    data['commodity_vol_20'] = data.return_1d.rolling(20, min_periods=20).std(ddof=1)
    data['commodity_bias_20'] = data.price_index.div(data.price_index.groupby(segment).transform(lambda x: x.rolling(20, min_periods=20).mean()))-1
    # Conservative prefix maximum: no feature can be released before any earlier input in its price chain.
    data['state_known_date'] = data.known_date.cummax()
    assert data.state_known_date.notna().all()
    data['market_kind'] = kind
    return data


def align_market(native, sessions):
    """Strictly earlier local-date observations only; as-of feature state, never a filled return series."""
    right = native[['trade_date', 'state_known_date', *MARKET_FACTORS]].rename(columns={'trade_date': 'commodity_source_date'})
    right = right.sort_values(['state_known_date', 'commodity_source_date'])
    result = pd.merge_asof(pd.DataFrame({'prediction_date': sessions}), right,
                           left_on='prediction_date', right_on='state_known_date', allow_exact_matches=False)
    valid = result.commodity_source_date.notna()
    assert (result.loc[valid, 'commodity_source_date'] < result.loc[valid, 'prediction_date']).all()
    assert (result.loc[valid, 'state_known_date'] < result.loc[valid, 'prediction_date']).all()
    return result.set_index('prediction_date')


def paired_returns(stock, native, sessions):
    """Use matching endpoint AND start dates on the two markets, never synthetic zero returns."""
    own = native.set_index('trade_date').reindex(sessions)
    previous = pd.Series(sessions, index=sessions).shift(1)
    exact_interval = own.previous_source_date.eq(previous)
    rc = own.return_1d.where(exact_interval)
    rs = stock.stock_return.where(exact_interval)
    known = own.return_known_date.where(exact_interval)
    return rs.to_numpy(float), rc.to_numpy(float), known.to_numpy(dtype='datetime64[ns]')


def rolling_pair_stats(rs, rc, known, sessions, window, minimum):
    """Return beta, correlation and counts; windows end on the session before decision t."""
    def prior_windows(values, pad):
        return np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(window, pad, dtype=values.dtype), values]), window)[:len(values)]
    s = prior_windows(rs, np.nan)
    c = prior_windows(rc, np.nan)
    k = prior_windows(known, np.datetime64('NaT','ns'))
    valid = np.isfinite(s) & np.isfinite(c) & (k < sessions.to_numpy(dtype='datetime64[ns]')[:, None])
    n = valid.sum(axis=1)
    safe_n = np.maximum(n, 1)
    mean_s = np.where(valid, s, 0).sum(axis=1) / safe_n
    mean_c = np.where(valid, c, 0).sum(axis=1) / safe_n
    ds = np.where(valid, s-mean_s[:, None], 0)
    dc = np.where(valid, c-mean_c[:, None], 0)
    ss = (ds*ds).sum(axis=1)
    cc = (dc*dc).sum(axis=1)
    sc = (ds*dc).sum(axis=1)
    eligible = (n >= minimum) & (cc / np.maximum(n-1, 1) > VARIANCE_FLOOR)
    beta = np.divide(sc, cc, out=np.full(len(n), np.nan), where=eligible)
    denom = np.sqrt(ss*cc)
    corr = np.divide(sc, denom, out=np.full(len(n), np.nan), where=eligible & (ss > 0))
    assert np.nanmax(np.abs(corr), initial=0) <= 1+1e-12
    return beta, np.clip(corr, -1, 1), n


def pair_factors(stock, native, aligned, sessions):
    rs, rc, known = paired_returns(stock, native, sessions)
    b60, corr60, n60 = rolling_pair_stats(rs, rc, known, sessions, 60, 48)
    b120, _, n120 = rolling_pair_stats(rs, rc, known, sessions, 120, 96)
    result = aligned.copy()
    result['commodity_beta_120'] = b120
    result['commodity_beta_60_diagnostic'] = b60
    result['commodity_corr_60'] = corr60
    result['commodity_beta_change'] = b60-b120
    result['commodity_exposure_momentum'] = b120 * result.commodity_mom_20
    result['commodity_stock_deviation'] = stock.stock_mom_20 - result.commodity_exposure_momentum
    result['valid_pairs_60'] = n60
    result['valid_pairs_120'] = n120
    result['stock_mom_20_diagnostic'] = stock.stock_mom_20
    result['pair_window_end_date'] = pd.Series(sessions, index=sessions).shift(1)
    return result


def make_panel(sessions, pool, histories):
    """Pool comes from listed stock dates, without conditioning on forward label or factor availability."""
    rows = []
    for item in pool.itertuples(index=False):
        dates = sessions[(sessions >= max(START, item.list_date)) & (sessions <= END)]
        if pd.notna(item.delist_date):
            dates = dates[dates < item.delist_date]
        hist = histories[item.ticker].loc[dates]
        rows.append(pd.DataFrame({'stock_id': item.ticker, 'prediction_date': dates,
                                  'stock_active': hist.active.to_numpy(), 'adjusted_close': hist.adjusted_close.to_numpy(),
                                  'list_date':item.list_date, 'delist_date':item.delist_date}))
    panel = pd.concat(rows, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    assert not panel.duplicated(KEYS).any()
    return panel


def make_pairs(panel, mapping, histories, natives, aligned, sessions):
    keys_by_stock = {ticker: pd.DatetimeIndex(g.prediction_date) for ticker, g in panel.groupby('stock_id')}
    parts = []
    for link in mapping.itertuples(index=False):
        dates = keys_by_stock[link.ticker]
        dates = dates[(dates >= link.valid_from) & (dates < link.valid_to)]
        if not len(dates):
            continue
        frame = pair_factors(histories[link.ticker], natives[link.commodity], aligned[link.commodity], sessions).loc[dates].copy()
        frame.index.name = 'prediction_date'
        frame = frame.reset_index()
        frame['stock_id'], frame['commodity_id'] = link.ticker, link.commodity
        frame['mapping_valid_from'], frame['mapping_valid_to'] = link.valid_from, link.valid_to
        frame['mapping_evidence_available_date'] = link.evidence_available_date
        frame['mapping_evidence_known_asof'] = frame.prediction_date.gt(link.evidence_available_date)
        frame['mapping_pit_verified'] = bool(link.point_in_time_verified)
        frame['mapping_historical_business_assumed_stable'] = bool(link.historical_business_assumed_stable)
        frame['mapping_evidence_url'] = link.evidence_url
        frame['market_release_timestamp_verified'] = False
        parts.append(frame)
    result = pd.concat(parts, ignore_index=True).sort_values(PAIR_KEYS).reset_index(drop=True)
    assert not result.duplicated(PAIR_KEYS).any()
    return result


def aggregate_pairs(panel, pairs):
    grouped = pairs.groupby(KEYS, sort=False)
    values = grouped[list(NEW_FACTORS)].mean()
    counts = grouped[list(NEW_FACTORS)].count().rename(columns={f: f'valid_commodity_count_{f}' for f in NEW_FACTORS})
    meta = grouped.agg(commodity_ids=('commodity_id', lambda x: sorted(x.tolist())),
                       commodity_count=('commodity_id', 'size'),
                       known_mapping_evidence_count=('mapping_evidence_known_asof', 'sum'),
                       pit_verified_mapping_count=('mapping_pit_verified', 'sum'))
    result = panel.merge(values.join(counts).join(meta).reset_index(), on=KEYS, how='left', validate='one_to_one')
    result['commodity_ids'] = result.commodity_ids.map(lambda value: [] if not isinstance(value, list) else value)
    for c in ['commodity_count', 'known_mapping_evidence_count', 'pit_verified_mapping_count', *counts.columns]:
        result[c] = result[c].fillna(0).astype('int16')
    assert result.commodity_ids.map(len).eq(result.commodity_count).all()
    return result


def as_date(code):
    return pd.to_datetime(pd.Series(code).astype(str), format='%Y%m%d', errors='coerce').to_numpy()


def attach_fundamentals(panel, events):
    anchors = panel[KEYS].rename(columns={'stock_id':'ticker','prediction_date':'trade_date'}).reset_index(drop=True)
    windows = build_fundamental_windows(anchors, events)
    date_codes = anchors.trade_date.map(date_code).to_numpy()
    assert (windows['available']<=date_codes[:,None,None]).all()
    assert (windows['announced']<date_codes[:,None,None]).all()
    assert (windows['periods']<=date_codes[:,None]).all()
    values = windows['raw'][:, -1, :]
    panel[list(FEATURE_COLUMNS)] = values
    panel['fundamental_report_period'] = as_date(windows['periods'][:, -1])
    for i, field in enumerate(FEATURE_COLUMNS):
        panel[f'{field}_available_from'] = as_date(windows['available'][:, -1, i])
        panel[f'{field}_announcement_date'] = as_date(windows['announced'][:, -1, i])
    panel['fundamental_component_event_ids'] = list(windows['source_ids'][:, -1, :].tolist())
    return panel


def split_name(dates):
    return pd.Series(np.select([dates.between('2021-01-01','2023-12-31'), dates.between('2024-01-01','2024-12-31'), dates.between('2025-01-01','2025-12-31')],
                               ['train','validation','test'], default='unavailable'), index=dates.index)


def build_labels(panel, histories, sessions):
    labels = []
    for ticker, g in panel.groupby('stock_id'):
        dates = pd.DatetimeIndex(g.prediction_date)
        hist = histories[ticker]
        end = pd.Series(sessions, index=sessions).shift(-60)
        value = hist.adjusted_close.shift(-60).div(hist.adjusted_close)-1
        labels.append(pd.DataFrame({'stock_id':ticker,'prediction_date':dates,
                                    'label_end_date':end.reindex(dates).to_numpy(),
                                    'forward_return_60':value.reindex(dates).to_numpy()}))
    result = pd.concat(labels, ignore_index=True)
    result['forward_return_60'] = result.forward_return_60.where(np.isfinite(result.forward_return_60))
    group = result.groupby('prediction_date').forward_return_60
    count = group.transform('count')
    rank = group.rank(method='average', ascending=True)
    result['forward_rank_60'] = (2*(rank-1)/(count-1)).where(count.ge(2))-1
    result['valid_rank_stock_count'] = count.astype('int16')
    result['prediction_split'] = split_name(result.prediction_date)
    result['label_end_split'] = split_name(result.label_end_date)
    result['same_split_label'] = result.forward_return_60.notna() & result.prediction_split.eq(result.label_end_split)
    result['safe_split'] = result.prediction_split.where(result.same_split_label, 'unavailable')
    return result


def add_masks(table, columns):
    for c in columns:
        assert not np.isinf(table[c].to_numpy(float)).any(), c
        table[f'mask_{c}'] = table[c].notna()
    return table


def statistics(table, columns, level):
    rows = []
    for c in columns:
        x = table[c].dropna()
        row = {'level':level,'factor':c,'rows':len(table),'valid':len(x),'missing_rate':1-len(x)/len(table),
               'mean':x.mean(),'std':x.std(ddof=1),'min':x.min(),'max':x.max()}
        row.update({f'p{int(q*100):02}':x.quantile(q) for q in (.01,.05,.25,.5,.75,.95,.99)})
        rows.append(row)
    return rows


def verify_original_features(panel, factor):
    reference = factor.rename(columns={'ticker':'stock_id','trade_date':'prediction_date'})
    reference = reference.merge(panel[KEYS+list(FACTOR_COLUMNS)],on=KEYS,how='inner',validate='one_to_one',suffixes=('_old','_new'))
    for column in FACTOR_COLUMNS:
        np.testing.assert_array_equal(reference[f'{column}_old'].to_numpy(float),reference[f'{column}_new'].to_numpy(float))
    anchors = pd.read_parquet(REFERENCE_ANCHORS).rename(columns={'ticker':'stock_id','trade_date':'prediction_date'})
    match = anchors.merge(panel[KEYS+list(FEATURE_COLUMNS)],on=KEYS,validate='one_to_one')
    assert len(match)==len(anchors)
    with np.load(REFERENCE_WINDOWS) as old:
        np.testing.assert_array_equal(match[list(FEATURE_COLUMNS)].to_numpy(float),old['raw'][match.fundamental_index,-1,:])
    duplicates = [(a,b) for a in FACTOR_COLUMNS for b in NEW_FACTORS if panel[a].equals(panel[b])]
    return len(reference),len(match),duplicates


def verify_labels(panel, sessions):
    valid = panel.forward_return_60.notna()
    assert panel.loc[valid, 'stock_active'].all()
    assert (sessions.get_indexer(panel.loc[valid,'label_end_date']) - sessions.get_indexer(panel.loc[valid,'prediction_date']) == 60).all()
    rank = panel.forward_rank_60.dropna()
    assert rank.between(-1, 1).all()
    daily = panel.groupby('prediction_date').forward_rank_60.mean().dropna()
    assert np.allclose(daily, 0, atol=1e-12)
    assert panel.loc[panel.valid_rank_stock_count.lt(2), 'forward_rank_60'].isna().all()
    old = pd.read_parquet(REFERENCE_LABELS, columns=['ticker','trade_date','return_60d','label_end_date']).drop_duplicates()
    old = old.rename(columns={'ticker':'stock_id','trade_date':'prediction_date'})
    for c in ('prediction_date','label_end_date'):
        old[c] = pd.to_datetime(old[c]).astype('datetime64[ns]')
    assert not old.duplicated(KEYS).any()
    match = old.merge(panel[KEYS+['forward_return_60','label_end_date','same_split_label']],on=KEYS,how='left',validate='one_to_one',suffixes=('_old','_new'))
    assert match.same_split_label.all() and match.label_end_date_old.equals(match.label_end_date_new)
    np.testing.assert_allclose(match.return_60d,match.forward_return_60,rtol=0,atol=0)
    return len(match), float(daily.abs().max())


def manual_values(stock, native, sessions, prediction):
    """Independent scalar calculation from observed dates, closes and return chains."""
    # The last real quote with a source/availability date before the prediction.
    visible = native[native.state_known_date.lt(prediction)]
    last = visible.iloc[-1]
    if last.market_kind == 'futures':
        r = (visible.close / visible.same_contract_previous_close - 1).to_numpy(float)
        price = None
    else:
        price = visible.raw_price.to_numpy(float)
        r = np.concatenate([[np.nan], price[1:]/price[:-1]-1])
    values = {}
    for h in (5,20,60):
        if len(r) <= h:
            value = np.nan
        elif price is None:
            value = np.prod(1+r[-h:])-1
        else:
            value = price[-1]/price[-h-1]-1
        values[f'commodity_mom_{h}'] = value
    values['commodity_vol_20'] = np.std(r[-20:],ddof=1) if len(r)>=20 else np.nan
    prices = np.cumprod(np.r_[1.,1+r[-19:]]) if price is None else price[-20:]
    values['commodity_bias_20'] = prices[-1]/prices.mean()-1
    # Match actual close-to-close intervals on source dates, using no synthetic observations.
    own = native.set_index('trade_date')
    location = sessions.get_loc(prediction)
    beta = {}; corr = {}; counts = {}
    for window,minimum in ((60,48),(120,96)):
        a,b = [],[]
        for i in range(max(1,location-window),location):
            d,previous = sessions[i],sessions[i-1]
            if d not in own.index:
                continue
            item = own.loc[d]
            if item.previous_source_date != previous or not item.return_known_date < prediction:
                continue
            stock_now,stock_prev = stock.loc[d,'adjusted_close'],stock.loc[previous,'adjusted_close']
            if item.market_kind == 'futures':
                cr = item.close/item.same_contract_previous_close-1
            else:
                cr = item.raw_price/own.loc[previous,'raw_price']-1
            sr = stock_now/stock_prev-1
            if np.isfinite(sr) and np.isfinite(cr):
                a.append(sr);b.append(cr)
        counts[window]=len(a); beta[window]=corr[window]=np.nan
        if len(a)>=minimum and np.var(b,ddof=1)>VARIANCE_FLOOR:
            beta[window]=np.cov(a,b,ddof=1)[0,1]/np.var(b,ddof=1)
            if np.var(a,ddof=1)>0:
                corr[window]=np.corrcoef(a,b)[0,1]
    values['commodity_beta_120']=beta[120]
    values['commodity_corr_60']=corr[60]
    values['commodity_beta_change']=beta[60]-beta[120]
    values['commodity_exposure_momentum']=beta[120]*values['commodity_mom_20']
    sm = stock.loc[prediction,'adjusted_close']/stock.iloc[location-20].adjusted_close-1 if location>=20 else np.nan
    values['commodity_stock_deviation']=sm-values['commodity_exposure_momentum']
    return values, counts, last.trade_date


def verify_manual(pairs, histories, natives, sessions):
    rng = np.random.default_rng(42)
    records=[]
    for commodity, g in pairs.groupby('commodity_id'):
        for period in (g[g.prediction_date.lt('2023-01-01')],g[g.prediction_date.ge('2023-01-01')]):
            chosen=period.iloc[int(rng.integers(len(period)))]
            vals,counts,source=manual_values(histories[chosen.stock_id],natives[commodity],sessions,chosen.prediction_date)
            assert source==chosen.commodity_source_date
            assert counts[60]==chosen.valid_pairs_60 and counts[120]==chosen.valid_pairs_120
            for factor in NEW_FACTORS:
                np.testing.assert_allclose(chosen[factor],vals[factor],rtol=1e-10,atol=1e-12,equal_nan=True)
                delta=abs(chosen[factor]-vals[factor]) if pd.notna(chosen[factor]) else np.nan
                records.append({'stock_id':chosen.stock_id,'commodity_id':commodity,'prediction_date':chosen.prediction_date,
                                'factor':factor,'program_value':chosen[factor],'independent_value':vals[factor],
                                'absolute_difference':delta,'source_date':source,'valid_pairs_60':counts[60],'valid_pairs_120':counts[120],'passed':True})
    return pd.DataFrame(records)


def verify_future_changes(mapping, bars, adjustment, market_sources, sessions, histories, natives, aligned):
    cutoff = pd.Timestamp('2023-06-30')
    for commodity, links in mapping.groupby('commodity'):
        ticker=links.iloc[0].ticker
        source,kind=market_sources[commodity]
        modified=source.copy()
        mask=pd.to_datetime(modified.trade_date).gt(cutoff)
        if kind=='futures':
            modified.loc[mask,'return_1d']=(1+modified.loc[mask,'return_1d'])*1.02-1
            modified.loc[mask,'close']=modified.loc[mask,'same_contract_previous_close']*(1+modified.loc[mask,'return_1d'])
        else:
            modified.loc[mask,'raw_price']*=1.5
        new_native=native_market(modified,kind)
        own=bars[bars.ticker.eq(ticker)].copy()
        own.loc[own.trade_date.gt(cutoff),'close']*=1.3
        new_stock=stock_history(own,adjustment[adjustment.ticker.eq(ticker)],sessions)
        original=pair_factors(histories[ticker],natives[commodity],aligned[commodity],sessions)
        changed=pair_factors(new_stock,new_native,align_market(new_native,sessions),sessions)
        pd.testing.assert_frame_equal(original.loc[:cutoff],changed.loc[:cutoff],check_exact=True)
        assert not original.loc[cutoff+pd.Timedelta(days=1):,list(NEW_FACTORS)].equals(changed.loc[cutoff+pd.Timedelta(days=1):,list(NEW_FACTORS)])
    return {'commodities':len(market_sources),'cutoff':str(cutoff.date()),'all_historical_new_factors_exact':True}


def factor_specs():
    rows=[{'factor':name,'group':'quantitative','formula':spec[1],'source':f'factor_v2/factor_features_v2.parquet; {spec[0]}'} for name,spec in FACTOR_SPECS.items()]
    formulas=('disclosed weighted average ROE, decimal','(revenue-operating_cost)/revenue',
              'parent_net_profit/revenue','total_liabilities/total_assets','current_assets/current_liabilities','cash/current_liabilities')
    rows.extend({'factor':name,'group':'fundamental','formula':formula,'source':'fundamental_v2_pit_fields.parquet, latest disclosed quarter; existing V2 formulas'} for name,formula in zip(FEATURE_COLUMNS, formulas))
    formulas=('C[t]/C[t-5]-1','C[t]/C[t-20]-1','C[t]/C[t-60]-1','std(sample, 20 real daily returns)','C[t]/mean(C[t-19:t])-1',
              'Cov(rs,rc,120)/Var(rc,120)','Corr(rs,rc,60)','Beta_60-Beta_120','Beta_120*commodity_mom_20','stock_mom_20-Beta_120*commodity_mom_20')
    rows.extend({'factor':name,'group':'commodity_state' if name in MARKET_FACTORS else 'commodity_exposure','formula':formula,
                 'source':'issue_resolution/continuous_returns.parquet; prices/{brent,natural_gas}.parquet'+('; stock_daily_bar and stock_adjust_factor' if name in EXPOSURE_FACTORS else '')} for name,formula in zip(NEW_FACTORS,formulas))
    assert tuple(r['factor'] for r in rows)==ALL_FACTORS
    return pd.DataFrame(rows)


def build(output=OUTPUT):
    output=Path(output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    inputs=[CALENDAR,POOL,MAPPING,BARS,ADJUST,FACTOR,PIT,RETURNS,*SPOT_PATHS.values(),REFERENCE_LABELS,REFERENCE_ANCHORS,REFERENCE_WINDOWS]
    before={str(p):hash_file(p) for p in inputs}
    sessions,pool,mapping,bars,adjustment,factor,events=read_inputs()
    histories={ticker:stock_history(group,adjustment[adjustment.ticker.eq(ticker)],sessions) for ticker,group in bars.groupby('ticker')}
    assert set(histories)==set(pool.ticker)
    market_sources={c:(g.copy(),'futures') for c,g in pd.read_parquet(RETURNS).groupby('commodity')}
    for c,path in SPOT_PATHS.items():
        market_sources[c]=(pd.read_parquet(path),'spot')
    assert set(market_sources)==set(mapping.commodity)
    natives={};aligned={}
    for c,(source,kind) in market_sources.items():
        if kind=='futures':
            np.testing.assert_allclose(source.return_1d,source.close/source.same_contract_previous_close-1,rtol=1e-12,atol=1e-12,equal_nan=True)
        natives[c]=native_market(source,kind)
        aligned[c]=align_market(natives[c],sessions)
    print('Loaded 66 stock histories and eight native commodity return histories.',flush=True)
    panel=make_panel(sessions,pool,histories)
    pairs=make_pairs(panel,mapping,histories,natives,aligned,sessions)
    panel=aggregate_pairs(panel,pairs)
    original_keys=panel[KEYS].copy()
    assert len(ALL_FACTORS)==28 and len(set(ALL_FACTORS))==28
    panel=panel.merge(factor.rename(columns={'ticker':'stock_id','trade_date':'prediction_date'}),on=KEYS,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(original_keys,panel[KEYS])
    panel=attach_fundamentals(panel,events)
    print(f'Built features independently of labels: {len(pairs):,} pair rows, {len(panel):,} stock-date rows.',flush=True)
    labels=build_labels(panel,histories,sessions)
    panel=panel.merge(labels,on=KEYS,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(original_keys,panel[KEYS])
    pairs=add_masks(pairs,NEW_FACTORS);panel=add_masks(panel,ALL_FACTORS)
    assert not panel.duplicated(KEYS).any() and panel.stock_id.nunique()==66
    assert pairs.stock_id.nunique()==49 and pairs.commodity_id.nunique()==8
    assert panel.loc[panel.commodity_count.eq(0),list(NEW_FACTORS)].isna().all().all()
    assert pairs.commodity_corr_60.dropna().between(-1,1).all()
    assert pairs.loc[pairs.commodity_beta_120.notna(),'valid_pairs_120'].ge(96).all()
    assert pairs.loc[pairs.commodity_corr_60.notna(),'valid_pairs_60'].ge(48).all()
    assert pairs.loc[pairs.commodity_beta_change.notna(),'valid_pairs_60'].ge(48).all()
    assert pairs.loc[pairs.commodity_beta_change.notna(),'valid_pairs_120'].ge(96).all()
    assert pairs.commodity_source_date.lt(pairs.prediction_date).all() and pairs.state_known_date.lt(pairs.prediction_date).all()
    assert pairs.pair_window_end_date.lt(pairs.prediction_date).all()
    for field in NEW_FACTORS:
        n=panel[f'valid_commodity_count_{field}']
        assert n.le(panel.commodity_count).all() and n.gt(0).equals(panel[field].notna())
    single=panel.loc[panel.commodity_count.eq(1),KEYS+list(NEW_FACTORS)]
    single_pairs=pairs[KEYS+list(NEW_FACTORS)].merge(single[KEYS],on=KEYS,validate='many_to_one')
    comparison_keys=single.merge(single_pairs,on=KEYS,validate='one_to_one',suffixes=('_stock','_pair'))
    for field in NEW_FACTORS:
        np.testing.assert_array_equal(comparison_keys[f'{field}_stock'],comparison_keys[f'{field}_pair'])
    matched, rank_mean=verify_labels(panel,sessions)
    quant_match, fundamental_match, duplicates=verify_original_features(panel,factor)
    manual=verify_manual(pairs,histories,natives,sessions)
    future=verify_future_changes(mapping,bars,adjustment,market_sources,sessions,histories,natives,aligned)
    stats=pd.DataFrame(statistics(panel,ALL_FACTORS,'stock')+statistics(pairs,NEW_FACTORS,'stock_commodity'))
    yearly=panel.assign(year=panel.prediction_date.dt.year).groupby('year').agg(stock_dates=('stock_id','size'),stocks=('stock_id','nunique'),
            active_stock_dates=('stock_active','sum'),valid_return=('forward_return_60','count'),valid_rank=('forward_rank_60','count'),
            same_split_valid_labels=('same_split_label','sum'),mapped_stock_dates=('commodity_count',lambda x:int(x.gt(0).sum())))
    yearly['cross_split_valid_labels']=yearly.valid_return-yearly.same_split_valid_labels
    overlap=[]
    for a,b in combinations(sorted(mapping.commodity.unique()),2):
        tickers=sorted(set(mapping.loc[mapping.commodity.eq(a),'ticker'])&set(mapping.loc[mapping.commodity.eq(b),'ticker']))
        if tickers:overlap.append({'commodity_a':a,'commodity_b':b,'overlap_stocks':len(tickers),'stock_ids':','.join(tickers)})
    overlaps=pd.DataFrame(overlap)
    checks={'passed':True,'stocks':int(panel.stock_id.nunique()),'mapped_stocks':int(pairs.stock_id.nunique()),'commodities':int(pairs.commodity_id.nunique()),
            'mapping_links':len(mapping),'stock_date_rows':len(panel),'stock_commodity_date_rows':len(pairs),'stock_date_duplicates':0,'stock_commodity_date_duplicates':0,
            'valid_forward_return':int(panel.forward_return_60.notna().sum()),'valid_forward_rank':int(panel.forward_rank_60.notna().sum()),
            'valid_same_split_labels':int(panel.same_split_label.sum()),'reference_60d_labels_exact':matched,'rank_daily_mean_max_abs':rank_mean,
            'original_quantitative_rows_exact':quant_match,'original_latest_fundamental_rows_exact':fundamental_match,'exact_duplicate_old_new_factors':duplicates,
            'manual_factor_checks':len(manual),'manual_stock_commodity_date_cases':len(manual)//10,'manual_all_passed':bool(manual.passed.all()),
            'manual_max_abs_difference':float(manual.absolute_difference.max()),
            'future_perturbation':future,'inf_count':0,'market_source_date_violations':0,'fundamental_pit_date_violations':0,
            'mapping_pit_verified_links':int(mapping.point_in_time_verified.sum()),'pre_evidence_pair_rows':int((~pairs.mapping_evidence_known_asof).sum()),
            'mapping_mode':'fixed_research_mapping_with_unverified_historical_flags','spot_first_publication_times_verified':False,
            'end_to_end_strict_pit_verified':False,
            'input_sha256_unchanged':True,'no_model_training_or_factor_effectiveness_analysis':True}
    print('Independent factor calculations, forward-label equality, rank range, and future perturbations passed.',flush=True)
    # Preserve real native market evidence and the aligned, prior-release state used at decision time.
    state_columns=['trade_date','previous_source_date','return_1d','price_index','known_date','return_known_date','state_known_date','market_kind',*MARKET_FACTORS]
    native_table=pd.concat([g[state_columns].assign(commodity_id=c) for c,g in natives.items()],ignore_index=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.exposure_',dir=output.parent) as tmp:
        stage=Path(tmp)/'data';stage.mkdir()
        pairs.to_parquet(stage/'stock_commodity_factors.parquet',index=False)
        # Make the 28 numerical feature columns contiguous; diagnostics and masks are metadata.
        first=KEYS+list(ALL_FACTORS)
        panel=panel[first+[x for x in panel if x not in first]]
        panel.to_parquet(stage/'stock_factors.parquet',index=False)
        native_table.to_parquet(stage/'commodity_native_states.parquet',index=False)
        factor_specs().to_csv(stage/'factor_definitions.csv',index=False)
        stats.to_csv(stage/'factor_quality.csv',index=False)
        yearly.to_csv(stage/'yearly_labels.csv')
        overlaps.to_csv(stage/'mapping_overlap.csv',index=False)
        manual.to_csv(stage/'manual_factor_checks.csv',index=False)
        assert before=={str(p):hash_file(p) for p in inputs}
        manifest={'version':'commodity_exposure_factor_v1','research_start':str(START.date()),'research_end':str(END.date()),'prediction_horizon':60,
                  'factor_columns':list(ALL_FACTORS),'stock_key':KEYS,'pair_key':PAIR_KEYS,'missing_mask_true_means_valid':True,'source_sha256':before,
                  'fundamental_event_ids':'0-based row indices of PIT source sorted by ticker, report_period, field, announcement_date, version_id',
                  'pairing_policy':'exact source endpoint and previous market-session start; 60/120 prior A-share sessions, no price forward-fill, minimum 48/96, variance floor 1e-12',
                  'market_state_policy':'native real observations, continuous same-contract returns for six futures; EIA raw spot for two; state available strictly after source/known local date',
                  'universe_policy':'fixed 66-stock research universe intersect listing dates; all listed dates retained, inactive anchors marked; mapping fixed after user confirmation',
                  'labels_policy':'stock close(t+60)/close(t)-1 with both active; full research-period target retained, same_split_label and safe_split prevent split boundary leakage',
                  'normalization':'none; raw values and masks', 'artifacts':{x.name:hash_file(x) for x in stage.iterdir()}}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        (stage/'quality_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
        stage.rename(output)
    print(json.dumps(checks,ensure_ascii=False,indent=2),flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    build(parser.parse_args().output)

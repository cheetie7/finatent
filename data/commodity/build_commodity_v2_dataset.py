"""Build an isolated Fundamental V2 Dataset using the audited futures returns."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from data.commodity.build_fundamental_v2_dataset import hash_file
from data.commodity.fundamental_v2_dataset import (DEFAULT_ROOT, MULTI_HORIZON_ROOT, MARKET_COLUMNS,
    PREDICTION_HORIZONS, FundamentalV2Dataset)
from data.commodity.preprocessing import TrainOnlyScaler
from models.commodity.model import create_model
from models.commodity.runner import read_config
from models.commodity.standalone_experiment import daily_dataset
from models.commodity.trainer import make_loader

R = Path('data/commodity')
OUT = R / 'commodity_v2'
FIXED = R / 'issue_resolution/commodity_features_rollover_fixed.parquet'
RETURNS = R / 'issue_resolution/continuous_returns.parquet'
FIELDS = list(MARKET_COLUMNS[:4])
KEYS = ['commodity', 'trade_date']
SPOTS = {'brent', 'natural_gas'}


def hashes(root):
    return {str(p): hash_file(p) for p in sorted(root.rglob('*')) if p.is_file()}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def window_rows(labels, size):
    counts = np.zeros(size + 1, dtype=np.int64)
    np.add.at(counts, labels.window_start.to_numpy(), 1)
    np.add.at(counts, labels.window_stop.to_numpy(), -1)
    return counts[:-1].cumsum()


def daily_features(previous, sessions):
    fixed = pd.read_parquet(FIXED)
    returns = pd.read_parquet(RETURNS)
    assert not fixed.duplicated(KEYS).any() and not returns.duplicated(KEYS).any()
    assert set(fixed.commodity) == set(previous.commodity) - SPOTS
    # Independently reconstruct all four features from the single-contract returns.
    metadata = []
    for commodity, group in returns.groupby('commodity'):
        group = group.sort_values('trade_date').set_index('trade_date')
        np.testing.assert_allclose(group.return_1d, group.close / group.same_contract_previous_close - 1,
                                   rtol=1e-12, atol=1e-12, equal_nan=True)
        r = group.return_1d
        expected = pd.DataFrame({FIELDS[0]: r, FIELDS[1]: (1+r).rolling(20).apply(np.prod, raw=True)-1,
                                 FIELDS[2]: (1+r).rolling(60).apply(np.prod, raw=True)-1,
                                 FIELDS[3]: r.rolling(20).std()})
        aligned = fixed[fixed.commodity.eq(commodity)].set_index('trade_date')
        source = pd.DatetimeIndex(aligned.source_trade_date)
        assert (source < aligned.index).all()
        assert (sessions.get_indexer(source) + 1 == sessions.get_indexer(aligned.index)).all()
        np.testing.assert_allclose(aligned[FIELDS], expected.reindex(source), rtol=1e-12, atol=1e-12, equal_nan=True)
        meta = aligned.reset_index().merge(group[['source', 'source_update_date']].reset_index().rename(
            columns={'trade_date': 'source_trade_date'}), on='source_trade_date', validate='many_to_one')
        metadata.append(meta)
    domestic = pd.concat(metadata, ignore_index=True)
    domestic['feature_basis'] = 'same_contract_close_to_close_rule_a'
    daily = [domestic]
    spot_paths = []
    for commodity in sorted(SPOTS):
        path = R / 'prices' / f'{commodity}.parquet'
        spot_paths.append(path)
        raw = pd.read_parquet(path)
        raw.trade_date = pd.to_datetime(raw.trade_date)
        raw.available_from = pd.to_datetime(raw.available_from)
        raw = raw.set_index('trade_date').sort_index()
        assert raw.index.is_unique
        price = raw.raw_price.where(raw.available_from <= raw.index)
        lagged = price.reindex(sessions).ffill().shift(1)
        source_day = pd.Series(raw.index, index=raw.index).where(price.notna()).reindex(sessions).ffill().shift(1)
        ref = pd.DataFrame({field: lagged.pct_change(h, fill_method=None) for field,h in zip(FIELDS[:3],(1,20,60))})
        ref[FIELDS[3]] = ref[FIELDS[0]].rolling(20).std()
        original = previous[previous.commodity.eq(commodity)][KEYS+FIELDS].drop_duplicates('trade_date').copy()
        np.testing.assert_allclose(original[FIELDS], ref.reindex(original.trade_date), rtol=1e-12, atol=1e-12, equal_nan=True)
        original['source_trade_date'] = source_day.reindex(original.trade_date).to_numpy()
        assert (original.source_trade_date < original.trade_date).all()
        original['source'] = raw.source.iloc[0]
        original['feature_basis'] = 'eia_spot_legacy_calendar_alignment'
        daily.append(original)
    result = pd.concat(daily, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    assert not result.duplicated(KEYS).any()
    return result, spot_paths


def distribution(old, new, train_validation, old_scalers, new_scalers):
    rows, impact = [], []
    for (commodity, split), group in train_validation.groupby(['commodity','split']):
        counts = window_rows(group, len(old))
        use = counts > 0
        changed = np.abs(old.loc[use,FIELDS].to_numpy(float)-new.loc[use,FIELDS].to_numpy(float)) > 1e-10
        impact.append({'commodity':commodity,'split':split,'samples':len(group), 'unique_input_dates':old.loc[use,'trade_date'].nunique(),
                       'changed_window_cells_pct':100*np.average(changed.any(axis=1),weights=counts[use]),
                       **{f'{field}_changed_pct':100*np.average(changed[:,i],weights=counts[use]) for i,field in enumerate(FIELDS)}})
        for name, frame, scalers in [('old',old,old_scalers),('new',new,new_scalers)]:
            raw = np.repeat(frame.loc[use,FIELDS].to_numpy(np.float32), counts[use], axis=0)
            scaler = scalers[commodity]
            z = (raw-scaler.mean[:4].astype(np.float32))/scaler.scale[:4].astype(np.float32)
            for i,field in enumerate(FIELDS):
                x, zs = raw[:,i].astype(float), z[:,i].astype(float)
                q = np.quantile(x,[.01,.5,.99])
                rows.append(dict(commodity=commodity,split=split,version=name,field=field,n=len(x),
                    mean=x.mean(),std=x.std(),min=x.min(),p01=q[0],p50=q[1],p99=q[2],max=x.max(),
                    z_mean=zs.mean(),z_std=zs.std(),outside_3sd_pct=100*np.mean(abs(zs)>3)))
    return pd.DataFrame(rows), pd.DataFrame(impact)


def build(out=OUT):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Existing output: {out}')
    original_hashes = hashes(DEFAULT_ROOT) | hashes(MULTI_HORIZON_ROOT)
    manifest = read_json(DEFAULT_ROOT/'manifest.json')
    multi_manifest = read_json(MULTI_HORIZON_ROOT/'manifest.json')
    old = pd.read_parquet(DEFAULT_ROOT/'features.parquet')
    original_labels = pd.read_parquet(DEFAULT_ROOT/'labels.parquet', columns=['split','window_start','window_stop'])
    expanded = pd.read_parquet(MULTI_HORIZON_ROOT/'labels.parquet', columns=['commodity','split','window_start','window_stop','common','prediction_horizon'])
    calendar_path = Path('data/normalized/pilot_2019_2025/trading_calendar.parquet')
    calendar = pd.read_parquet(calendar_path)
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,'trade_date']).sort_values().unique())
    sessions = sessions[sessions >= '2019-12-01']
    daily, spot_paths = daily_features(old, sessions)
    source_hashes = {str(p):hash_file(p) for p in [FIXED,RETURNS,calendar_path,*spot_paths]}
    new = old.copy()
    joined = old[KEYS].merge(daily[KEYS+FIELDS], on=KEYS, how='left', validate='many_to_one', indicator=True)
    assert joined._merge.eq('both').all() and joined[KEYS].equals(old[KEYS])
    new[FIELDS] = joined[FIELDS]
    pd.testing.assert_frame_equal(new.drop(columns=FIELDS), old.drop(columns=FIELDS), check_exact=True)
    pd.testing.assert_frame_equal(new.loc[new.commodity.isin(SPOTS)],old.loc[old.commodity.isin(SPOTS)],check_exact=True)
    # All existing label windows (including holdout index) retain finite Commodity inputs.
    used = (window_rows(expanded,len(old)) > 0) | (window_rows(original_labels,len(old)) > 0)
    assert np.isfinite(new.loc[used,FIELDS].to_numpy(np.float32)).all()
    bounds = manifest['split_bounds']['train']
    fit = (window_rows(original_labels[original_labels.split.eq('train')],len(old)) > 0) & new.trade_date.between(*bounds)
    fit_rows = new.loc[fit]
    assert fit_rows.groupby('commodity').size().to_dict() == manifest['train_market_fit_rows']
    old_scalers, new_scalers = {}, {}
    for commodity, group in fit_rows.groupby('commodity'):
        old_scaler = TrainOnlyScaler.load(DEFAULT_ROOT/'preprocessing'/f'{commodity}_scaler.json')
        # Reuse training fit logic, but retain the Stock half byte-for-byte in float64.
        refitted = TrainOnlyScaler.fit(group,list(MARKET_COLUMNS),*bounds)
        np.testing.assert_array_equal(refitted.mean[4:],old_scaler.mean[4:])
        np.testing.assert_array_equal(refitted.scale[4:],old_scaler.scale[4:])
        if commodity in SPOTS:
            np.testing.assert_array_equal(refitted.mean,old_scaler.mean)
            np.testing.assert_array_equal(refitted.scale,old_scaler.scale)
        old_scalers[commodity],new_scalers[commodity]=old_scaler,refitted
    labels = expanded[expanded.common & expanded.prediction_horizon.eq(60) & expanded.split.isin(['train','validation'])]
    stats, impact = distribution(old,new,labels,old_scalers,new_scalers)
    basis = {'domestic':'Rule A, max daily volume, open interest tie-break; daily return close(t)/same contract close(t-1)-1; compound 20/60 sessions; rolling 20-session sample std; strictly prior market date',
             'spot':'original EIA spot calendar alignment and price-ratio returns; actual historical release times unverified',
             'fixed_source':str(FIXED),'continuous_returns_source':str(RETURNS)}
    with TemporaryDirectory(prefix='.commodity_v2_',dir=out.parent) as tmp:
        stage = Path(tmp)/'artifact'
        base, multi = stage/'dataset', stage/'dataset_multi_horizon'
        # Preserve labels, PIT arrays, masks, and factor preprocessing as independent exact copies.
        shutil.copytree(DEFAULT_ROOT,base,ignore=shutil.ignore_patterns('features.parquet','manifest.json','audit.json'))
        shutil.copytree(MULTI_HORIZON_ROOT,multi,ignore=shutil.ignore_patterns('manifest.json'))
        new.to_parquet(base/'features.parquet',index=False)
        for commodity, scaler in new_scalers.items():
            if commodity not in SPOTS:
                scaler.save(base/'preprocessing'/f'{commodity}_scaler.json')
        daily.to_parquet(stage/'commodity_daily_features.parquet',index=False)
        stats.to_csv(stage/'distribution_comparison.csv',index=False)
        impact.to_csv(stage/'window_impact.csv',index=False)
        manifest.update(version='fundamental_v2_commodity_v2',original_dataset_root=str(DEFAULT_ROOT),
                        commodity_feature_basis=basis,commodity_source_sha256=source_hashes,
                        normalization='Commodity refit on identical V2 train physical rows; Stock/Factor/Fundamental unchanged',
                        original_dataset_sha256=original_hashes)
        write_json(base/'manifest.json',manifest)
        old_multi_hash = multi_manifest['frozen_input_sha256']
        new_frozen = {str(out/'dataset'/Path(p).relative_to(DEFAULT_ROOT)): hash_file(base/Path(p).relative_to(DEFAULT_ROOT))
                      for p in old_multi_hash}
        multi_manifest.update(version='fundamental_v2_commodity_v2_multi_horizon',source_root=str(out/'dataset'),
            normalization='frozen Commodity V2 train-only scalers shared across all horizons',frozen_input_sha256=new_frozen)
        write_json(multi/'manifest.json',multi_manifest)
        for source,dest in [(DEFAULT_ROOT,base),(MULTI_HORIZON_ROOT,multi)]:
            for p in source.rglob('*'):
                if p.is_file() and p.name not in ('manifest.json','features.parquet','audit.json') and p.name not in [f'{c}_scaler.json' for c in new_scalers if c not in SPOTS]:
                    assert hash_file(p) == hash_file(dest/p.relative_to(source)),p
        pd.testing.assert_frame_equal(pd.read_parquet(base/'features.parquet'),new,check_exact=True)
        assert original_hashes == hashes(DEFAULT_ROOT) | hashes(MULTI_HORIZON_ROOT)
        stage.rename(out)
    return out


def verify(out=OUT):
    out = Path(out)
    root, multi = out/'dataset',out/'dataset_multi_horizon'
    manifest = read_json(root/'manifest.json')
    assert manifest['original_dataset_sha256'] == hashes(DEFAULT_ROOT) | hashes(MULTI_HORIZON_ROOT)
    assert all(hash_file(Path(p)) == h for p,h in read_json(multi/'manifest.json')['frozen_input_sha256'].items())
    assert all(hash_file(Path(p)) == h for p,h in manifest['commodity_source_sha256'].items())
    cfg = read_config('config/commodity_models_round1.yaml')
    cfg.update(dataset_root=str(root),multi_horizon_root=str(multi),prediction_horizon=60,sample_mode='common')
    cfg['training']['batch_size']=8
    torch.set_num_threads(2)
    old_cfg = dict(cfg,dataset_root=str(DEFAULT_ROOT),multi_horizon_root=str(MULTI_HORIZON_ROOT))
    checked = 0
    forwards = 0
    calendar = pd.read_parquet('data/normalized/pilot_2019_2025/trading_calendar.parquet')
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,'trade_date']).sort_values().unique())
    labels = pd.read_parquet(multi/'labels.parquet',filters=[('split','in',['train','validation'])])
    key_columns = ['commodity','ticker','trade_date']
    index_columns = key_columns+['split','window_start','window_stop','fundamental_index']
    assert not labels.duplicated(key_columns+['prediction_horizon']).any()
    assert np.isfinite(labels.target_return).all()
    np.testing.assert_array_equal(sessions.get_indexer(labels.target_end_date)-sessions.get_indexer(labels.trade_date),
                                  labels.prediction_horizon)
    assert labels.target_end_date.eq(labels.label_end_date).all()
    for split in ('train','validation'):
        group = labels[labels.split.eq(split)]
        start,end = manifest['split_bounds'][split]
        assert group.trade_date.between(start,end).all() and group.target_end_date.between(start,end).all()
    reference = labels[labels.common & labels.prediction_horizon.eq(60)][index_columns].sort_values(key_columns).reset_index(drop=True)
    for horizon in PREDICTION_HORIZONS:
        group = labels[labels.common & labels.prediction_horizon.eq(horizon)][index_columns].sort_values(key_columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(reference,group,check_exact=True)
    standalone_dates = 0
    for commodity in cfg['commodities']:
        for split in ('train','validation'):
            original = make_loader(old_cfg,commodity,split)
            corrected = make_loader(cfg,commodity,split)
            pd.testing.assert_frame_equal(original.dataset.samples_frame,corrected.dataset.samples_frame,check_exact=True)
            original_batch, corrected_batch = next(iter(original)), next(iter(corrected))
            for key in original_batch:
                if key in ('commodity_x','commodity_raw_x','features'):
                    continue
                if isinstance(original_batch[key],torch.Tensor):
                    torch.testing.assert_close(original_batch[key],corrected_batch[key],rtol=0,atol=0,equal_nan=True)
                else:
                    assert original_batch[key] == corrected_batch[key],key
            assert corrected_batch['commodity_x'].shape == (8,60,4)
            assert torch.isfinite(corrected_batch['commodity_x']).all()
            assert corrected_batch['commodity_mask'].all()
            with torch.no_grad():
                for name in cfg['models']:
                    prediction=create_model(cfg,name).eval()(corrected_batch)
                    assert prediction.shape==(8,1) and torch.isfinite(prediction).all()
                    forwards += 1
            checked += 1
            # The standalone experiment uses legacy 60-day samples; verify the same normalized daily windows.
            standalone = FundamentalV2Dataset(root=root,commodity=commodity,split=split)
            date_frame, inputs = daily_dataset(standalone,sessions)
            common = corrected.dataset.samples_frame.drop_duplicates('trade_date').set_index('trade_date')
            rows = common.loc[date_frame.trade_date]
            index = rows.window_start.to_numpy()[:,None] + np.arange(60)
            np.testing.assert_array_equal(inputs,corrected.dataset.market[index,:4])
            standalone_dates += len(date_frame)
    # Exercise all horizon options as well as independent sample mode through the same loader.
    horizon_checks = 0
    for horizon in PREDICTION_HORIZONS:
        for mode in ('common','independent'):
            selected = dict(cfg,prediction_horizon=horizon,sample_mode=mode)
            loader = make_loader(selected,'copper','validation')
            batch = next(iter(loader))
            assert (batch['prediction_horizon']==horizon).all()
            assert batch['commodity_x'].shape==(8,60,4) and torch.isfinite(batch['commodity_x']).all()
            horizon_checks += 1
    # Check each new input date against the previously persisted lead/lag analysis in train/validation only.
    lead = pd.read_parquet(Path('experiments/commodity_v2/lead_lag/daily_aligned_returns.parquet'),
                           filters=[('trade_date','>=',pd.Timestamp('2021-01-01')),('trade_date','<=',pd.Timestamp('2024-12-31'))])
    lead = lead[lead.direction.eq('forward')].drop_duplicates(KEYS)
    daily = pd.read_parquet(out/'commodity_daily_features.parquet',filters=[('trade_date','<=',pd.Timestamp('2024-12-31'))])
    match = lead.merge(daily,on=KEYS,validate='one_to_one')
    assert len(match)==len(lead)
    np.testing.assert_allclose(match[['historical_20','historical_60']], match[FIELDS[1:3]], rtol=1e-12, atol=1e-12)
    audit = {'passed':True,'loader_batches':checked,'model_forward_checks':forwards,'lead_lag_matched_dates':len(match),'standalone_matched_dates':standalone_dates,
             'horizon_mode_checks':horizon_checks,'train_validation_label_rows_checked':len(labels),
             'common_keys_per_horizon':len(reference),'cross_split_label_count':0,
             'original_dataset_hashes_unchanged':True,'all_existing_label_windows_commodity_finite':True,
             'test_set_evaluated':False,'formal_training_started':False}
    write_json(out/'audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if not args.verify_only:
        build(args.out)
    verify(args.out)

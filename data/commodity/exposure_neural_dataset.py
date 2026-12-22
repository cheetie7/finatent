"""Read-only adapter from the frozen full-pool LightGBM panel to neural rank models."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.exposure_factors import BARS, ADJUST, CALENDAR, FEATURE_COLUMNS, OUTPUT as SOURCE, hash_file
from data.commodity.exposure_lightgbm_experiment import (
    BASELINE, KEYS, TARGET, OUTPUT as INITIAL, prepare_panel, rank_targets,
)
from data.commodity.exposure_lightgbm_test_2025 import OUTPUT as TEST, load_test
from data.commodity.exposure_commodity_only_ablation import OUTPUT as M4_ROOT, NEW_FEATURES
from data.commodity.exposure_hierarchical_ranking import OUTPUT as HIERARCHICAL
from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor
from data.commodity.preprocessing import TrainOnlyScaler

STATIC_COLUMNS = tuple(BASELINE)
STOCK_COLUMNS = CommodityRankingDataset.BRANCH_COLUMNS['stock']
STOCK_FEATURES = Path('data/commodity/fundamental_v2/dataset/features.parquet')
SPLIT_COUNTS = {'train': 31720, 'validation': 8871, 'test': 8851}
WINDOW = 60
STOCK_FORMULAS = {
    'stock_return_1d': 'P_t / P_(t-1) - 1',
    'stock_return_20d': 'P_t / P_(t-20) - 1',
    'stock_return_60d': 'P_t / P_(t-60) - 1',
    'stock_volatility_20d': 'sample std of last 20 daily returns (ddof=1)',
    'log_amount': 'log1p(daily amount in CNY)',
    'turnover': 'daily turnover fraction',
}


def fit_static(train):
    """Same scaler transform as Factor V2, with the requested 1/99% bounds."""
    if not train.safe_split.eq('train').all() or train.empty:
        raise ValueError('Static scaler requires training samples only')
    if not train.label_end_date.le(pd.Timestamp('2023-12-31')).all():
        raise ValueError('Training labels cross the cutoff')
    values = train[list(STATIC_COLUMNS)].to_numpy(float)
    lower, upper, mean, scale = [], [], [], []
    for column in values.T:
        valid = column[np.isfinite(column)]
        lo, hi = np.quantile(valid, [.01, .99]) if len(valid) else (0., 0.)
        clipped = np.clip(valid, lo, hi)
        lower.append(lo)
        upper.append(hi)
        mean.append(clipped.mean() if len(valid) else 0.)
        scale.append((clipped.std() or 1.) if len(valid) else 1.)
    return FactorV2Preprocessor(STATIC_COLUMNS, lower, upper, mean, scale, '2023-12-31')


def load_panel(source=SOURCE, include_test=True):
    initial_config = json.loads((INITIAL/'experiment_config.json').read_text())
    assert initial_config['feature_sets']['M1'] == list(STATIC_COLUMNS)
    train_val, pair24, _ = prepare_panel(source)
    if include_test:
        test, pair25, _, _ = load_test(source)
        panel = pd.concat([train_val, test], ignore_index=True)
        pair = pd.concat([pair24[KEYS+['commodity_id']],pair25[KEYS+['commodity_id']]],ignore_index=True)
    else:
        panel = train_val
        pair = pair24[KEYS+['commodity_id']]
    panel = panel.sort_values(KEYS).reset_index(drop=True)
    meta = KEYS + ['safe_split', 'label_end_date', 'forward_return_60', TARGET]
    old_train = pd.read_csv(INITIAL/'sample_predictions.csv', parse_dates=['prediction_date','label_end_date'], float_precision='round_trip')
    old = old_train[meta]
    if include_test:
        old_test = pd.read_csv(TEST/'sample_predictions.csv', parse_dates=['prediction_date','label_end_date'], float_precision='round_trip')
        old_test['safe_split'] = 'test'
        old = pd.concat([old,old_test[meta]],ignore_index=True)
    old = old.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(panel[meta], old, check_dtype=False, check_exact=True)
    assert panel.safe_split.value_counts().to_dict() == {k:v for k,v in SPLIT_COUNTS.items() if include_test or k!='test'}
    assert panel.stock_active.all() and panel.stock_id.nunique() == 49
    assert not panel.duplicated(KEYS).any()
    np.testing.assert_array_equal(panel[TARGET], rank_targets(panel))
    # Keep the historical PIT evidence checks for both training and evaluation.
    # The canonical six fields have explicit availability metadata in their source.
    fields = list(FEATURE_COLUMNS)
    columns = KEYS + ['fundamental_report_period'] + [f'{f}_{suffix}' for f in fields for suffix in ('available_from','announcement_date')]
    filters = None if include_test else [('prediction_date','<',pd.Timestamp('2025-01-01'))]
    evidence = pd.read_parquet(source/'stock_factors.parquet', columns=columns, filters=filters).merge(panel[KEYS+fields], on=KEYS, validate='one_to_one')
    assert len(evidence) == len(panel)
    assert (evidence.fundamental_report_period.isna() | evidence.fundamental_report_period.le(evidence.prediction_date)).all()
    for f in fields:
        valid = evidence[f].notna()
        assert evidence.loc[valid, f'{f}_available_from'].le(evidence.loc[valid,'prediction_date']).all()
        assert evidence.loc[valid, f'{f}_announcement_date'].lt(evidence.loc[valid,'prediction_date']).all()
    groups = pair.groupby(KEYS).commodity_id.apply(lambda x: '|'.join(sorted(x))).rename('group').reset_index()
    panel = panel.merge(groups, on=KEYS, validate='one_to_one')
    assert panel.group.nunique() == 11
    return panel


def frozen_m4(panel):
    """Inference-only subprocess avoids mixing LightGBM and Torch OpenMP runtimes."""
    config_path = M4_ROOT/'experiment_config.json'
    config = json.loads(config_path.read_text())
    spec = next(x for x in config['model_files'] if x['model']=='M4')
    model_path = M4_ROOT/spec['model_path']
    expected_hash = spec['model_sha256']
    assert hash_file(model_path) == expected_hash
    assert config['feature_sets']['M4'] == list(NEW_FEATURES['M4'])
    assert config['prediction_iteration'] == 200 and spec['num_trees'] == 200
    config = config | {'model_files':[spec]}
    previous_path = HIERARCHICAL/'ranked_predictions.csv'
    original_path = M4_ROOT/'sample_predictions.csv'
    previous_hash = hash_file(previous_path)
    original_hash = hash_file(original_path)
    with TemporaryDirectory(prefix='m4_inference_') as scratch:
        root = Path(scratch)
        meta = KEYS + ['label_end_date','forward_return_60',TARGET,'commodity_count']
        panel[meta+list(NEW_FEATURES['M4'])].to_parquet(root/'panel.parquet', index=False)
        (root/'config.json').write_text(json.dumps(config))
        subprocess.run([sys.executable, '-m', 'data.commodity.exposure_lightgbm_test_worker',
                        str(root/'panel.parquet'), str(root/'config.json'), str(M4_ROOT),
                        str(root/'predictions.parquet')], check=True)
        result = pd.read_parquet(root/'predictions.parquet')
    pd.testing.assert_frame_equal(result[meta], panel[meta], check_dtype=False, check_exact=True)
    # Only scores and keys are needed in frozen evaluation files; never load their target columns.
    compare = panel[KEYS+['group','safe_split']].assign(M4_score=result.M4_score).query("safe_split!='train'").drop(columns='safe_split')
    previous = pd.read_csv(previous_path, usecols=list(compare.columns), parse_dates=['prediction_date'], float_precision='round_trip')
    previous = previous[previous.prediction_date.dt.year.isin(compare.prediction_date.dt.year.unique())]
    pd.testing.assert_frame_equal(compare.sort_values(KEYS).reset_index(drop=True),
                                  previous[compare.columns].sort_values(KEYS).reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    cols = KEYS+['M4_score']
    original = pd.read_csv(original_path,usecols=cols,parse_dates=['prediction_date'],float_precision='round_trip')
    original = original[original.prediction_date.dt.year.isin(compare.prediction_date.dt.year.unique())]
    pd.testing.assert_frame_equal(compare[cols].sort_values(KEYS).reset_index(drop=True),
                                  original[cols].sort_values(KEYS).reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    assert hash_file(model_path)==expected_hash and hash_file(previous_path)==previous_hash
    assert hash_file(original_path)==original_hash
    return result.M4_score.to_numpy(float), expected_hash, previous_hash


def market_sessions(end='2025-12-31'):
    calendar = pd.read_parquet(CALENDAR)
    dates = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,'trade_date']).sort_values().unique())
    return dates[(dates >= '2019-12-01') & (dates <= end)].as_unit('ns')


def stock_daily_features(bars, adjustments, sessions):
    """Reproduce the six original stage2.py definitions on the market calendar."""
    bars = bars.assign(trade_date=pd.to_datetime(bars.trade_date)).set_index('trade_date').reindex(sessions)
    adjustments = adjustments.assign(effective_date=pd.to_datetime(adjustments.effective_date))
    factor = adjustments.sort_values('effective_date').set_index('effective_date').backward_factor.reindex(sessions, method='ffill')
    price = pd.to_numeric(bars.close, errors='coerce') * factor
    result = pd.DataFrame(index=sessions)
    for n in (1,20,60):
        result[f'stock_return_{n}d'] = price.pct_change(n, fill_method=None)
    result['stock_volatility_20d'] = result.stock_return_1d.rolling(20).std()
    result['log_amount'] = np.log1p(pd.to_numeric(bars.amount_cny, errors='coerce'))
    result['turnover'] = pd.to_numeric(bars.turnover, errors='coerce')
    result['active'] = bars.trade_status.eq(1)
    return result


def stock_arrays(panel, sessions, frozen_scaler=None):
    """Use the frozen daily stock rows once per ticker/date, never per commodity."""
    columns = ['ticker','trade_date','active',*STOCK_COLUMNS]
    market = pd.read_parquet(STOCK_FEATURES, columns=columns, filters=[('trade_date','<=',sessions.max())]).drop_duplicates()
    market.trade_date = pd.to_datetime(market.trade_date)
    assert not market.duplicated(['ticker','trade_date']).any()
    tickers = sorted(panel.stock_id.unique())
    raw = np.full((len(tickers), len(sessions), len(STOCK_COLUMNS)), np.nan, dtype=np.float64)
    for i, ticker in enumerate(tickers):
        rows = market[market.ticker.eq(ticker)].set_index('trade_date').reindex(sessions)
        values = rows[list(STOCK_COLUMNS)].to_numpy(float)
        raw[i] = np.where(rows.active.eq(True).to_numpy()[:,None], values, np.nan)
    positions = pd.Index(tickers).get_indexer(panel.stock_id)
    ends = sessions.get_indexer(panel.prediction_date)
    assert (positions>=0).all() and (ends>=WINDOW-1).all()
    assert ((sessions.get_indexer(panel.label_end_date)-ends)==60).all()
    # Fit one shared scaler on distinct historical observations actually in training windows,
    # including 2020 warm-up observations used by those windows.
    used = np.zeros(raw.shape[:2], bool)
    for pos,end in zip(positions[panel.safe_split.eq('train')],ends[panel.safe_split.eq('train')]):
        used[pos,end-WINDOW+1:end+1] = True
    _, times = np.where(used)
    fit = pd.DataFrame(raw[used], columns=STOCK_COLUMNS).assign(trade_date=sessions[times])
    assert fit.trade_date.max() <= pd.Timestamp('2023-12-31')
    scaler = frozen_scaler
    if scaler is None:
        scaler = TrainOnlyScaler.fit(fit, STOCK_COLUMNS, fit.trade_date.min(), '2023-12-31')
    values, mask = scaler.transform(raw)
    assert np.isfinite(values).all()
    return values, mask, positions, ends, scaler, used, raw


class ExposureNeuralData:
    """Shared data and training-only scaler state for all three split adapters."""
    def __init__(self, source=SOURCE, include_test=True, preprocessing=None):
        self.panel = load_panel(source, include_test)
        self.panel['M4_score'], self.m4_sha256, self.frozen_prediction_sha256 = frozen_m4(self.panel)
        assert self.panel.groupby(['prediction_date','group']).M4_score.nunique().eq(1).all()
        train = self.panel[self.panel.safe_split.eq('train')]
        stock_scaler = None
        if preprocessing is None:
            self.static_scaler = fit_static(train)
        else:
            static = preprocessing['static']
            stock = preprocessing['stock']
            assert static['columns']==list(STATIC_COLUMNS) and stock['columns']==list(STOCK_COLUMNS)
            assert static['train_end']==stock['train_end']=='2023-12-31'
            self.static_scaler = FactorV2Preprocessor(**{k:static[k] for k in ('columns','lower','upper','mean','scale','train_end')})
            stock_scaler = TrainOnlyScaler(**{k:stock[k] for k in ('columns','mean','scale','train_end')})
        self.static, self.static_mask = self.static_scaler.transform(self.panel[list(STATIC_COLUMNS)].to_numpy(float))
        self.sessions = market_sessions('2025-12-31' if include_test else '2024-12-31')
        (self.stock, self.stock_mask, self.positions, self.ends, self.stock_scaler,
         self.stock_fit_rows, self.stock_raw) = stock_arrays(self.panel, self.sessions, stock_scaler)
        if preprocessing is not None:
            assert self.preprocessing_state()==preprocessing
        self.targets = self.panel[TARGET].to_numpy(np.float32)
        assert np.isfinite(self.static).all() and np.isfinite(self.targets).all()

    def dataset(self, split):
        return ExposureNeuralDataset(self, split)

    def preprocessing_state(self):
        static = {name: getattr(self.static_scaler,name).tolist() for name in ('lower','upper','mean','scale')}
        stock = {name: getattr(self.stock_scaler,name).tolist() for name in ('mean','scale')}
        return {'static': static | {'columns':list(STATIC_COLUMNS), 'fit_samples':SPLIT_COUNTS['train'], 'train_end':'2023-12-31'},
                'stock': stock | {'columns':list(STOCK_COLUMNS), 'fit_rows':int(self.stock_fit_rows.sum()), 'train_end':'2023-12-31'},
                'm4_sha256':self.m4_sha256,'frozen_prediction_sha256':self.frozen_prediction_sha256}


class ExposureNeuralDataset(Dataset):
    def __init__(self, data, split):
        if split not in set(data.panel.safe_split):
            raise ValueError(f'Split was not loaded: {split}')
        self.data, self.split = data, split
        self.indices = np.flatnonzero(data.panel.safe_split.eq(split))
        self.samples_frame = data.panel.iloc[self.indices].reset_index(drop=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        d = self.data
        pos,end = d.positions[i], d.ends[i]
        window = slice(end-WINDOW+1,end+1)
        return {'static_x':torch.from_numpy(d.static[i].copy()),
                'static_mask':torch.from_numpy(d.static_mask[i].copy()),
                'stock_x':torch.from_numpy(d.stock[pos,window].copy()),
                'stock_mask':torch.from_numpy(d.stock_mask[pos,window].copy()),
                'target':torch.tensor(d.targets[i]), 'sample_index':int(index)}

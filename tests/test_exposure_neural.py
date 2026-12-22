import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.exposure_neural_dataset import (
    ExposureNeuralData, STATIC_COLUMNS, STOCK_COLUMNS, SPLIT_COUNTS, TARGET,
    BARS, ADJUST, M4_ROOT, HIERARCHICAL, STOCK_FEATURES, fit_static, stock_daily_features,
)
from data.commodity.exposure_factors import hash_file
from data.commodity.exposure_hierarchical_ranking import lexicographic_rank
from models.commodity.exposure_neural import create_model, MaskedStockEncoder
from models.commodity.exposure_neural_trainer import NeuralRankTrainer, make_loader, hierarchical_predictions, rank_metrics
from models.commodity.model import parameter_count


class ExposureNeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.paths = [M4_ROOT/'M4_200.txt', M4_ROOT/'sample_predictions.csv',
                     HIERARCHICAL/'ranked_predictions.csv', STOCK_FEATURES]
        cls.hashes = {p:hash_file(p) for p in cls.paths}
        cls.data = ExposureNeuralData()

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.hashes.items():
            if hash_file(path)!=expected:
                raise AssertionError(f'Frozen source changed: {path}')

    def test_three_split_keys_labels_dimensions_and_finite_masks(self):
        data = self.data
        self.assertEqual(data.panel.safe_split.value_counts().to_dict(),SPLIT_COUNTS)
        self.assertEqual(len(STATIC_COLUMNS),19)
        self.assertEqual(len(STOCK_COLUMNS),6)
        self.assertEqual(data.panel.stock_id.nunique(),49)
        self.assertFalse(data.panel.duplicated(['stock_id','prediction_date']).any())
        self.assertTrue(data.panel[TARGET].between(-1,1).all())
        for split in SPLIT_COUNTS:
            ds = data.dataset(split)
            self.assertEqual(len(ds),SPLIT_COUNTS[split])
            item = ds[0]
            self.assertEqual(tuple(item['static_x'].shape),(19,))
            self.assertEqual(tuple(item['static_mask'].shape),(19,))
            self.assertEqual(tuple(item['stock_x'].shape),(60,6))
            self.assertEqual(tuple(item['stock_mask'].shape),(60,6))
            self.assertEqual(item['target'].item(),np.float32(ds.samples_frame[TARGET].iloc[0]))
            self.assertTrue(torch.isfinite(item['stock_x']).all())
        self.assertTrue(np.isfinite(data.static).all())
        self.assertTrue(np.isfinite(data.stock).all())
        self.assertTrue((data.static[~data.static_mask]==0).all())
        self.assertTrue((data.stock[~data.stock_mask]==0).all())
        np.testing.assert_array_equal(data.static_mask,np.isfinite(data.panel[list(STATIC_COLUMNS)].to_numpy(float)))

    def test_training_only_scalers(self):
        d = self.data
        train = d.panel[d.panel.safe_split.eq('train')]
        raw = train[list(STATIC_COLUMNS)].to_numpy(float)
        for i,column in enumerate(raw.T):
            valid = column[np.isfinite(column)]
            lo,hi = np.quantile(valid,[.01,.99])
            clipped = np.clip(valid,lo,hi)
            np.testing.assert_allclose([d.static_scaler.lower[i], d.static_scaler.upper[i],
                                        d.static_scaler.mean[i],d.static_scaler.scale[i]],
                                       [lo,hi,clipped.mean(),clipped.std() or 1.],rtol=1e-12)
        altered = d.panel.copy()
        altered.loc[altered.safe_split.ne('train'),list(STATIC_COLUMNS)] = 1e9
        scaler = fit_static(altered[altered.safe_split.eq('train')])
        for name in ('lower','upper','mean','scale'):
            np.testing.assert_array_equal(getattr(scaler,name),getattr(d.static_scaler,name))
        with self.assertRaises(ValueError):
            fit_static(altered)
        fit = d.stock_raw[d.stock_fit_rows]
        np.testing.assert_allclose(d.stock_scaler.mean,np.nanmean(fit,axis=0))
        np.testing.assert_allclose(d.stock_scaler.scale,np.nanstd(fit,axis=0))
        self.assertLessEqual(d.sessions[np.where(d.stock_fit_rows)[1]].max(),pd.Timestamp('2023-12-31'))
        self.assertTrue((~d.stock_fit_rows[:,d.sessions>pd.Timestamp('2023-12-31')]).all())

    def test_future_raw_market_changes_do_not_change_historical_stock_window(self):
        ticker = '000060.SZ'
        d = self.data
        bars = pd.read_parquet(BARS,filters=[('ticker','=',ticker)])
        adjustment = pd.read_parquet(ADJUST,filters=[('ticker','=',ticker)])
        cutoff = pd.Timestamp('2023-06-30')
        original = stock_daily_features(bars,adjustment,d.sessions)
        changed = bars.copy()
        future = pd.to_datetime(changed.trade_date)>cutoff
        for name in ('close','amount_cny','turnover'):
            changed.loc[future,name] *= 100
        changed_adjustment = adjustment.copy()
        changed_adjustment.loc[pd.to_datetime(changed_adjustment.effective_date)>cutoff,'backward_factor'] *= 10
        perturbed = stock_daily_features(changed,changed_adjustment,d.sessions)
        pd.testing.assert_frame_equal(original.loc[:cutoff],perturbed.loc[:cutoff],check_exact=True)
        # Check the production frozen features against independent causal reconstruction.
        old = pd.read_parquet(STOCK_FEATURES,columns=['ticker','trade_date','active',*STOCK_COLUMNS],filters=[('ticker','=',ticker)]).drop_duplicates()
        old.trade_date = pd.to_datetime(old.trade_date)
        old = old.set_index('trade_date').sort_index()
        np.testing.assert_allclose(old[list(STOCK_COLUMNS)].to_numpy(float),
                                   original.loc[old.index,list(STOCK_COLUMNS)].to_numpy(float),rtol=1e-10,atol=1e-12,equal_nan=True)
        window = original.loc[:cutoff].tail(60)
        other = perturbed.loc[:cutoff].tail(60)
        position = d.positions[d.panel.stock_id.eq(ticker).to_numpy()][0]
        end = d.sessions.get_loc(cutoff)+1
        expected = d.stock[position,end-60:end]
        expected_mask = d.stock_mask[position,end-60:end]
        for frame in (window,other):
            frame = frame.copy()
            frame.loc[~frame.active,list(STOCK_COLUMNS)] = np.nan
            transformed,mask = d.stock_scaler.transform(frame[list(STOCK_COLUMNS)].to_numpy(float))
            np.testing.assert_allclose(transformed,expected,rtol=0,atol=1e-6)
            np.testing.assert_array_equal(mask,expected_mask)

    def test_static_mask_and_padding_invariance(self):
        torch.manual_seed(42)
        model = create_model('M8').eval()
        values = torch.randn(2,19)
        mask = torch.ones_like(values,dtype=torch.bool);mask[:,3] = False
        changed = values.clone();changed[:,3] = float('nan')
        with torch.no_grad():
            torch.testing.assert_close(model({'static_x':values,'static_mask':mask}),
                                       model({'static_x':changed,'static_mask':mask}))
        encoder = MaskedStockEncoder().eval()
        daily = torch.randn(1,7,6)
        a = torch.zeros(1,60,6);a[:,:7] = daily
        b = torch.full_like(a,1000)
        positions = torch.tensor([2,4,7,11,33,39,59])
        b[:,positions] = daily
        ma = torch.zeros_like(a,dtype=torch.bool);ma[:,:7] = True
        mb = torch.zeros_like(b,dtype=torch.bool);mb[:,positions] = True
        with torch.no_grad():
            expected = encoder.lstm(daily)[1][0][-1]
            torch.testing.assert_close(encoder(a,ma),expected,atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(encoder(b,mb),expected,atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(encoder(b,torch.zeros_like(mb)),torch.zeros_like(expected))

    def test_real_batch_cpu_checkpoint_and_eval_interface(self):
        config = {'device':'cpu','loss':'mse','optimizer':'adamw','learning_rate':.001,
                  'weight_decay':.0001,'batch_size':128,'dropout':.1,'seed':42,
                  'max_epochs':100,'gradient_clip_norm':1.,'num_workers':0}
        train_ds = self.data.dataset('train')
        # Restrict the training interface to one actual 128-sample batch.
        chosen = np.random.default_rng(42).choice(len(train_ds),128,replace=False)
        train_ds.indices = train_ds.indices[chosen]
        train_ds.samples_frame = train_ds.samples_frame.iloc[chosen].reset_index(drop=True)
        train = DataLoader(train_ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(42))
        batch = next(iter(train))
        self.assertEqual(batch['stock_x'].shape,(128,60,6))
        train_eval_ds = self.data.dataset('train')
        # RankIC is defined on complete daily cross-sections. A shuffled optimization
        # batch contains partial dates, so use a separate small, complete eval sample.
        eval_dates = sorted(train_eval_ds.samples_frame.prediction_date.unique())[:2]
        eval_keep = train_eval_ds.samples_frame.prediction_date.isin(eval_dates).to_numpy()
        train_eval_ds.indices = train_eval_ds.indices[eval_keep]
        train_eval_ds.samples_frame = train_eval_ds.samples_frame.loc[eval_keep].reset_index(drop=True)
        train_eval = DataLoader(train_eval_ds,batch_size=128,shuffle=False)
        ds = self.data.dataset('validation')
        # Only three actual daily cross-sections exercise the evaluation interface.
        keep = ds.samples_frame.prediction_date.isin(sorted(ds.samples_frame.prediction_date.unique())[:3]).to_numpy()
        ds.indices = ds.indices[keep]
        ds.samples_frame = ds.samples_frame.loc[keep].reset_index(drop=True)
        loader = DataLoader(ds,batch_size=128,shuffle=False)
        with tempfile.TemporaryDirectory() as temp:
            for name,count in [('M8',4609),('M9',11809)]:
                with self.subTest(model=name):
                    trainer = NeuralRankTrainer(self.data,name,Path(temp)/name,config)
                    self.assertEqual(parameter_count(trainer.model),count)
                    before = [p.detach().clone() for p in trainer.model.parameters()]
                    epoch_metrics = trainer.train_epoch(train,loader,1,train_eval)
                    self.assertTrue(np.isfinite(epoch_metrics['Train_MSE']))
                    self.assertTrue(np.isfinite(epoch_metrics['Validation_MSE']))
                    trainer.history.append(epoch_metrics)
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.model.parameters()))
                    self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,trainer.model.parameters())))
                    pred = trainer.predict(loader)
                    self.assertEqual(len(pred),len(ds))
                    np.testing.assert_array_equal(pred.M4_score,ds.samples_frame.M4_score)
                    self.assertTrue(np.isfinite(pred.raw_score).all())
                    for _,g in pred.groupby('prediction_date'):
                        np.testing.assert_array_equal(g.hierarchical_score,lexicographic_rank(g.M4_score,g.raw_score))
                    metrics = rank_metrics(pred)
                    self.assertEqual(metrics['hierarchical_valid_dates'],3)
                    self.assertTrue(np.isfinite(metrics['hierarchical_Top5_excess']))
                    trainer.save_checkpoint(1)
                    reloaded = NeuralRankTrainer(self.data,name,Path(temp)/name,config)
                    another = reloaded.infer_epoch(1,loader)
                    np.testing.assert_array_equal(pred.raw_score,another.raw_score)
                    np.testing.assert_array_equal(pred.hierarchical_score,another.hierarchical_score)

    def test_frozen_m4_scores_and_group_order(self):
        d = self.data
        self.assertEqual(d.panel.group.nunique(),11)
        self.assertTrue(d.panel.groupby(['prediction_date','group']).M4_score.nunique().eq(1).all())
        subset = d.panel[d.panel.prediction_date.eq(d.panel.prediction_date.min())].reset_index(drop=True)
        alt = np.arange(len(subset))*100.
        rank = hierarchical_predictions(subset,alt)
        np.testing.assert_array_equal(rank.M4_score,subset.M4_score)
        a = rank.M4_score.to_numpy()
        b = rank.hierarchical_score.to_numpy()
        self.assertTrue((b[:,None]>b[None,:])[a[:,None]>a[None,:]].all())
        self.assertEqual(d.m4_sha256,self.hashes[M4_ROOT/'M4_200.txt'])

    @unittest.skipUnless(torch.backends.mps.is_available(),'Metal MPS runtime unavailable on this execution host')
    def test_real_batch_mps_compatibility(self):
        config = {'device':'mps','loss':'mse','optimizer':'adamw','learning_rate':.001,
                  'weight_decay':.0001,'batch_size':128,'dropout':.1,'seed':42,
                  'max_epochs':100,'gradient_clip_norm':1.,'num_workers':0}
        batch = next(iter(make_loader(self.data,'train',config)))
        with tempfile.TemporaryDirectory() as temp:
            for name in ('M8','M9'):
                trainer = NeuralRankTrainer(self.data,name,Path(temp)/name,config)
                self.assertTrue(np.isfinite(trainer.optimize_batch(batch)))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.model.parameters()))


if __name__=='__main__':
    unittest.main()

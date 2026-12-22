import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.exposure_commodity_sequence import (
    CommoditySequenceData, KEYS, TARGET, COLUMNS, SECONDARY, WINDOW, SOURCE, OUTPUT,
    aligned_snapshots, group_snapshots, make_sequences, market_sessions, hash_file,
)
from data.commodity.exposure_factors import RETURNS, SPOT_PATHS, native_market
from data.commodity.exposure_neural_dataset import load_panel, SPLIT_COUNTS
from data.commodity.exposure_hierarchical_ranking import lexicographic_rank
from models.commodity.exposure_commodity_lstm import CommodityStateLSTM, CommodityStateEncoder, weighted_group_mse
from models.commodity.exposure_commodity_lstm_trainer import CommodityLSTMTrainer, make_loader, hierarchical_rankings, selection_metrics
from models.commodity.model import parameter_count


class CommoditySequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data=CommoditySequenceData()
        manifest=cls.data.manifest
        cls.hashes=manifest['source_sha256']|manifest['frozen_individual_weights']
        cls.config={'device':'cpu','loss':'mse','optimizer':'adamw','learning_rate':.001,'weight_decay':.0001,
                    'batch_size':128,'dropout':.1,'seed':42,'max_epochs':100,'gradient_clip_norm':1.,'num_workers':0}

    @classmethod
    def tearDownClass(cls):
        for path,digest in cls.hashes.items():
            if hash_file(Path(path))!=digest:
                raise AssertionError(f'Frozen input modified: {path}')

    def test_samples_and_endpoint_exact(self):
        d=self.data
        self.assertEqual(d.stock.safe_split.value_counts().to_dict(),SPLIT_COUNTS)
        self.assertEqual(d.groups.safe_split.value_counts().to_dict(),{'train':7311,'validation':1999,'test':2013})
        self.assertEqual(d.stock.stock_id.nunique(),49)
        self.assertEqual(d.groups.group.nunique(),11)
        self.assertFalse(d.groups.duplicated(['group','prediction_date']).any())
        self.assertFalse(d.stock.duplicated(KEYS).any())
        self.assertEqual(d.raw.shape,(11323,20,5))
        self.assertTrue(np.isfinite(d.values).all())
        self.assertTrue(np.array_equal(d.mask,np.isfinite(d.raw)))
        cols=KEYS+['safe_split','label_end_date','forward_return_60',TARGET,'group',*COLUMNS]
        reference=load_panel()[cols].sort_values(KEYS).reset_index(drop=True)
        actual=d.stock[cols].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(reference,actual,check_dtype=False,check_exact=True)
        np.testing.assert_array_equal(d.raw[d.stock.sequence_index,-1],d.stock[COLUMNS].to_numpy(float))
        self.assertTrue(d.stock.groupby(['group','prediction_date']).sequence_index.nunique().eq(1).all())
        for split,count in SPLIT_COUNTS.items():
            ds=d.dataset(split)
            self.assertEqual(len(ds.stock_frame),count)
            self.assertEqual(tuple(ds[0]['commodity_x'].shape),(20,5))
            self.assertEqual(tuple(ds[0]['commodity_mask'].shape),(20,5))
            self.assertEqual(ds.samples_frame.stock_count.sum(),count)

    def test_calendar_and_all_historical_pit_evidence(self):
        d=self.data
        sessions=market_sessions()
        positions=sessions.get_indexer(d.dates.ravel()).reshape(d.dates.shape)
        self.assertTrue((positions>=0).all())
        self.assertTrue((np.diff(positions,axis=1)==1).all())
        np.testing.assert_array_equal(d.dates[:,-1],d.groups.prediction_date.to_numpy(dtype='datetime64[ns]'))
        self.assertTrue(((sessions.get_indexer(d.groups.label_end_date)-positions[:,-1])==60).all())
        aligned=pd.read_parquet(OUTPUT/'aligned_market_snapshots.parquet')
        valid=aligned[COLUMNS].notna().any(axis=1)
        self.assertTrue(aligned.loc[valid,'commodity_source_date'].lt(aligned.loc[valid,'prediction_date']).all())
        self.assertTrue(aligned.loc[valid,'state_known_date'].lt(aligned.loc[valid,'prediction_date']).all())
        # Independently recreate the group means from the legal native states for each date.
        snapshots=group_snapshots(aligned,d.groups.group.unique())
        for group,g in d.groups.groupby('group'):
            daily=snapshots[snapshots.group.eq(group)].set_index('prediction_date')
            dates=d.dates[g.sequence_index]
            expected=daily.loc[dates.ravel(),COLUMNS].to_numpy(float).reshape(len(g),20,5)
            np.testing.assert_array_equal(d.raw[g.sequence_index],expected)

    def test_future_raw_market_perturbation_and_scaler_train_only(self):
        d=self.data
        sessions=market_sessions()
        cutoff=pd.Timestamp('2023-12-31')
        sources={c:(g.copy(),'futures') for c,g in pd.read_parquet(RETURNS).groupby('commodity')}
        for c,path in SPOT_PATHS.items():
            sources[c]=(pd.read_parquet(path),'spot')
        original=pd.read_parquet(SOURCE/'commodity_native_states.parquet')
        changed=[]
        for commodity,(source,kind) in sources.items():
            perturbed=source.copy()
            future=pd.to_datetime(perturbed.trade_date).gt(cutoff)
            if kind=='futures':
                perturbed.loc[future,'return_1d']=(1+perturbed.loc[future,'return_1d'])*1.02-1
                perturbed.loc[future,'close']=perturbed.loc[future,'same_contract_previous_close']*(1+perturbed.loc[future,'return_1d'])
            else:
                perturbed.loc[future,'raw_price']*=1.5
            changed.append(native_market(perturbed,kind).assign(commodity_id=commodity))
        changed=pd.concat(changed,ignore_index=True)
        a=aligned_snapshots(original,sessions)
        b=aligned_snapshots(changed,sessions)
        pd.testing.assert_frame_equal(a[a.prediction_date.le(cutoff)].reset_index(drop=True),
                                      b[b.prediction_date.le(cutoff)].reset_index(drop=True),check_exact=True)
        self.assertFalse(np.allclose(a.loc[a.prediction_date.gt(cutoff),COLUMNS].to_numpy(float),b.loc[b.prediction_date.gt(cutoff),COLUMNS].to_numpy(float),equal_nan=True))
        # Rebuild all training windows after modifying future original market observations.
        train=d.stock[d.stock.safe_split.eq('train')].drop(columns='sequence_index')
        snapshots=group_snapshots(b,d.groups.group.unique())
        group,_,raw,dates,values,mask,scaler,fit=make_sequences(train,snapshots,sessions)
        reference=d.groups[d.groups.safe_split.eq('train')].reset_index(drop=True)
        pd.testing.assert_frame_equal(group[['group','prediction_date']],reference[['group','prediction_date']],check_exact=True)
        np.testing.assert_array_equal(raw,d.raw[reference.sequence_index])
        np.testing.assert_array_equal(dates,d.dates[reference.sequence_index])
        np.testing.assert_array_equal(values,d.values[reference.sequence_index])
        np.testing.assert_array_equal(mask,d.mask[reference.sequence_index])
        self.assertFalse(fit.duplicated(['group','trade_date']).any())
        self.assertEqual(len(fit),d.manifest['scaler_fit_rows'])
        self.assertLessEqual(fit.trade_date.max(),cutoff)
        np.testing.assert_allclose(scaler.mean,d.manifest['preprocessing']['mean'],rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(scaler.scale,d.manifest['preprocessing']['scale'],rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(scaler.mean,np.nanmean(fit[COLUMNS].to_numpy(float),axis=0),rtol=1e-12)
        np.testing.assert_allclose(scaler.scale,np.nanstd(fit[COLUMNS].to_numpy(float),axis=0),rtol=1e-12)

    def test_weighted_stock_level_loss_and_gradient_equivalence(self):
        d=self.data
        group=d.groups[d.groups.safe_split.eq('train')].iloc[:35].copy()
        stocks=d.stock[d.stock.sequence_index.isin(group.sequence_index)]
        indexed=group.reset_index(drop=True).set_index('sequence_index')
        positions=indexed.index.get_indexer(stocks.sequence_index)
        prediction=torch.linspace(-.5,.5,len(group),dtype=torch.float64,requires_grad=True)
        expanded=(prediction[positions]-torch.tensor(stocks[TARGET].to_numpy(float))).square().mean()
        group_loss=weighted_group_mse(prediction,torch.tensor(group.target_mean.to_numpy(float)),
            torch.tensor(group.stock_count.to_numpy(float)),torch.tensor(group.within_label_variance.to_numpy(float)))
        torch.testing.assert_close(expanded,group_loss,rtol=1e-12,atol=1e-12)
        g1=torch.autograd.grad(expanded,prediction,retain_graph=True)[0]
        g2=torch.autograd.grad(group_loss,prediction)[0]
        torch.testing.assert_close(g1,g2,rtol=1e-12,atol=1e-12)

    def test_mask_padding_and_model_architecture(self):
        torch.manual_seed(42)
        model=CommodityStateLSTM().eval()
        self.assertEqual(parameter_count(model),1617)
        encoder=CommodityStateEncoder().eval()
        valid=torch.randn(1,5,5)
        a=torch.zeros(1,20,5);a[:,:5]=valid
        b=torch.full_like(a,float('nan'));positions=[1,3,8,12,19];b[:,positions]=valid
        ma=torch.zeros_like(a,dtype=torch.bool);ma[:,:5]=True
        mb=torch.zeros_like(b,dtype=torch.bool);mb[:,positions]=True
        with torch.no_grad():
            expected=encoder.lstm(valid)[1][0][-1]
            torch.testing.assert_close(encoder(a,ma),expected)
            torch.testing.assert_close(encoder(b,mb),expected)
            torch.testing.assert_close(encoder(b,torch.zeros_like(mb)),torch.zeros_like(expected))
            self.assertTrue(torch.isfinite(model({'commodity_x':b,'commodity_mask':mb})).all())

    def test_lexicographic_three_combinations_and_exact_ties(self):
        frame=pd.DataFrame({'stock_id':['a','b','c','d','e','f'],'prediction_date':pd.Timestamp('2024-01-02'),
                            'group':['g1','g1','g2','g2','g3','g3'],'sequence_index':[0,0,1,1,2,2],
                            'M1_score':[4,4,3,1,999,1000],'M8_raw_score':[0,1,5,4,999,1000],
                            'M9_raw_score':[2,0,0,1,999,1000]})
        primary=pd.DataFrame({'sequence_index':[0,1,2],'Commodity_score':[2.,2.,1.]})
        result=hierarchical_rankings(frame,primary)
        for model,secondary in SECONDARY.items():
            np.testing.assert_array_equal(result[f'{model}_score'],lexicographic_rank(result.Commodity_score,result[secondary]))
            self.assertGreater(result.loc[:3,f'{model}_score'].min(),result.loc[4:,f'{model}_score'].max())
        self.assertEqual(result.M10_score.iloc[0],result.M10_score.iloc[1])
        self.assertGreater(result.M11_score.iloc[2],result.M11_score.iloc[0])

    def test_real_batch_update_checkpoint_and_evaluation_interface(self):
        batch=next(iter(make_loader(self.data,'train',self.config)))
        self.assertEqual(tuple(batch['commodity_x'].shape),(128,20,5))
        with tempfile.TemporaryDirectory() as temp:
            trainer=CommodityLSTMTrainer(self.data,Path(temp),self.config)
            before=[p.detach().clone() for p in trainer.model.parameters()]
            self.assertTrue(np.isfinite(trainer.optimize_batch(batch)))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.model.parameters()))
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,trainer.model.parameters())))
            # Exercise complete cross-sections on two real validation days, without formal training.
            ds=self.data.dataset('validation')
            dates=sorted(ds.samples_frame.prediction_date.unique())[:2]
            keep=ds.samples_frame.prediction_date.isin(dates).to_numpy()
            ds.samples_frame=ds.samples_frame.loc[keep].reset_index(drop=True)
            ds.stock_frame=ds.stock_frame[ds.stock_frame.prediction_date.isin(dates)].reset_index(drop=True)
            ds.indices=ds.indices[keep];ds.targets=ds.targets[keep];ds.weights=ds.weights[keep];ds.variance=ds.variance[keep]
            loader=DataLoader(ds,batch_size=128,shuffle=False)
            expected=trainer.predict(loader)
            metrics=selection_metrics(expected)
            self.assertEqual(metrics['Commodity_valid_dates'],2)
            for model in SECONDARY:
                self.assertTrue(np.isfinite(metrics[f'{model}_Mean_RankIC']))
                self.assertTrue(np.isfinite(metrics[f'{model}_Top5_excess']))
            trainer.save_checkpoint(1)
            restored=CommodityLSTMTrainer(self.data,Path(temp),self.config)
            restored.load_checkpoint(1)
            actual=restored.predict(loader)
            pd.testing.assert_frame_equal(expected,actual,check_exact=True)

    @unittest.skipUnless(torch.backends.mps.is_available(),'Mac MPS runtime unavailable')
    def test_mps_real_batch(self):
        config=self.config|{'device':'mps'}
        batch=next(iter(make_loader(self.data,'train',config)))
        with tempfile.TemporaryDirectory() as temp:
            trainer=CommodityLSTMTrainer(self.data,Path(temp),config)
            self.assertTrue(np.isfinite(trainer.optimize_batch(batch)))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.model.parameters()))


if __name__=='__main__':
    unittest.main()

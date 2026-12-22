"""Validate all saved labels and PIT versions, plus live readers for all six horizons."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.build_fundamental_v2_dataset import hash_file
from data.commodity.fundamental_v2_dataset import (
    DEFAULT_ROOT, MULTI_HORIZON_ROOT, PREDICTION_HORIZONS, RAW_FIELDS, COMPONENTS,
    FundamentalV2Dataset, date_code,
)

R=Path("data/commodity")
KEYS=["ticker","commodity","trade_date"]
DATES=["ticker","trade_date"]


class MultiHorizonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels=pd.read_parquet(MULTI_HORIZON_ROOT/"labels.parquet")
        cls.old=pd.read_parquet(DEFAULT_ROOT/"labels.parquet")
        cls.manifest=json.loads((MULTI_HORIZON_ROOT/"manifest.json").read_text())
        cls.anchors=pd.read_parquet(MULTI_HORIZON_ROOT/"fundamental_anchors.parquet")
        calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
        cls.sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values())

    def test_all_label_boundaries_and_exact_original_horizon(self):
        z=self.labels
        self.assertFalse(z.duplicated(KEYS+["prediction_horizon"]).any())
        self.assertEqual(set(z.prediction_horizon),set(PREDICTION_HORIZONS))
        self.assertTrue(np.isfinite(z.target_return).all())
        self.assertTrue((self.sessions.get_indexer(z.target_end_date)-self.sessions.get_indexer(z.trade_date)==z.prediction_horizon).all())
        self.assertTrue(z.target_end_date.eq(z.label_end_date).all())
        for split,(start,end) in self.manifest["split_bounds"].items():
            g=z[z.split.eq(split)]
            self.assertTrue(g.trade_date.between(start,end).all() and g.target_end_date.between(start,end).all())
        old=self.old
        merged=old.merge(z[z.prediction_horizon.eq(60)],on=KEYS,how="outer",indicator=True,validate="one_to_one",suffixes=("_old","_new"))
        self.assertTrue(merged._merge.eq("both").all())
        np.testing.assert_array_equal(merged.return_60d,merged.target_return)
        self.assertTrue(merged.target_end_date_old.eq(merged.target_end_date_new).all())
        for field in ("window_start","window_stop","split"):
            self.assertTrue(merged[field+"_old"].eq(merged[field+"_new"]).all())

    def test_independently_recompute_all_stock_returns(self):
        z=self.labels
        bars=pd.read_parquet(R/"stock_inputs/stock_daily_bar.parquet")
        factors=pd.read_parquet(R/"stock_inputs/stock_adjust_factor.parquet")
        mapping=pd.read_parquet(R/"commodity_stock_mapping_initial.parquet")
        # Compute from actual endpoint price records and as-of effective-date factors,
        # rather than use the builder's calendar-array reconstruction.
        bars.trade_date=pd.to_datetime(bars.trade_date)
        factors.effective_date=pd.to_datetime(factors.effective_date)
        for ticker,g in z.groupby("ticker"):
            bar=bars[bars.ticker.eq(ticker)].set_index("trade_date").sort_index()
            fac=factors[factors.ticker.eq(ticker)].set_index("effective_date").sort_index().backward_factor
            current=bar.reindex(g.trade_date)
            target=bar.reindex(g.target_end_date)
            self.assertTrue(current.trade_status.eq(1).all() and target.trade_status.eq(1).all())
            a=current.close.to_numpy(float)*fac.reindex(g.trade_date,method="ffill").to_numpy(float)
            b=target.close.to_numpy(float)*fac.reindex(g.target_end_date,method="ffill").to_numpy(float)
            np.testing.assert_array_equal(b/a-1,g.target_return.to_numpy())
        relation=z.merge(mapping[["ticker","commodity","valid_from","valid_to"]],on=["ticker","commodity"],validate="many_to_one")
        self.assertTrue((relation.trade_date>=pd.to_datetime(relation.valid_from)).all())
        self.assertTrue((relation.target_end_date<pd.to_datetime(relation.valid_to)).all())

    def test_common_keys_and_all_input_offsets(self):
        z=self.labels
        count=z.groupby(KEYS).prediction_horizon.transform("nunique")
        self.assertTrue(z.common.eq(count.eq(6)).all())
        first=None
        for h in PREDICTION_HORIZONS:
            g=z[z.common&z.prediction_horizon.eq(h)].sort_values(KEYS)
            k=g[KEYS+["split","window_start","window_stop","fundamental_index"]].reset_index(drop=True)
            if first is None:first=k
            else:pd.testing.assert_frame_equal(first,k)
        self.assertEqual(len(first),self.manifest["common_keys"])
        self.assertTrue(z.groupby(KEYS)[["window_start","window_stop","fundamental_index","split"]].nunique().eq(1).all().all())
        market=pd.read_parquet(DEFAULT_ROOT/"features.parquet",columns=KEYS)
        pos=self.sessions.get_indexer(market.trade_date)
        starts=z.window_start.to_numpy();ends=z.window_stop.to_numpy()-1
        self.assertTrue((ends-starts==59).all() and (pos[ends]-pos[starts]==59).all())
        pd.testing.assert_frame_equal(market.iloc[ends][KEYS].reset_index(drop=True),z[KEYS].reset_index(drop=True),check_dtype=False)
        pd.testing.assert_frame_equal(self.anchors.iloc[z.fundamental_index][DATES].reset_index(drop=True),z[DATES].reset_index(drop=True),check_dtype=False)

    def test_old_and_new_pit_windows(self):
        with np.load(MULTI_HORIZON_ROOT/"fundamental_windows.npz") as f:
            windows=dict(f)
        old_anchors=pd.read_parquet(DEFAULT_ROOT/"fundamental_anchors.parquet")
        match=old_anchors.merge(self.anchors,on=DATES,how="left",validate="one_to_one",suffixes=("_old","_new"))
        with np.load(DEFAULT_ROOT/"fundamental_windows.npz") as old:
            for k in old.files:
                np.testing.assert_array_equal(old[k][match.fundamental_index_old],windows[k][match.fundamental_index_new])
        # Verify every new and old field event using independent binary search.
        events=pd.read_parquet(DEFAULT_ROOT/"fundamental_events.parquet")
        days=self.anchors.trade_date.map(date_code).to_numpy()
        self.assertTrue((windows["available"]<=days[:,None,None]).all())
        self.assertTrue((windows["announced"]<days[:,None,None]).all())
        ids=windows["source_ids"];periods=windows["periods"]
        for ticker,g in self.anchors.groupby("ticker"):
            idx=g.index.to_numpy()
            e=events[events.ticker.eq(ticker)].copy()
            e["period_code"]=e.report_period.map(date_code)
            e["event_day"]=e.available_from.map(date_code)
            latest=np.zeros(len(idx),np.int32)
            for row in e.itertuples():
                if row.event_day:
                    visible=days[idx]>=row.event_day
                    latest[visible]=np.maximum(latest[visible],row.period_code)
            np.testing.assert_array_equal(periods[idx,-1],latest)
            by={(period,field):x.sort_values(["available_from","announcement_date","version_id"]) for (period,field),x in e[e.event_day.gt(0)].groupby(["period_code","field"])}
            for slot in range(4):
                for period in np.unique(periods[idx,slot]):
                    selected=idx[periods[idx,slot]==period]
                    for field_index,field in enumerate(RAW_FIELDS):
                        series=by.get((period,field))
                        wanted=np.full(len(selected),-1,np.int32)
                        if series is not None:
                            loc=np.searchsorted(series.event_day.to_numpy(),days[selected],side="right")-1
                            valid=loc>=0
                            wanted[valid]=series.event_id.to_numpy()[loc[valid]]
                        np.testing.assert_array_equal(wanted,ids[selected,slot,field_index])

    def test_actual_dataset_and_dataloader(self):
        for split in ("train","validation","test"):
            reference=None
            for h in PREDICTION_HORIZONS:
                ds=FundamentalV2Dataset(commodity="copper",split=split,prediction_horizon=h)
                self.assertEqual(ds.sample_mode,"common")
                batch=next(iter(DataLoader(ds,batch_size=8,shuffle=False)))
                self.assertEqual(tuple(batch["commodity_x"].shape),(8,60,4))
                self.assertEqual(tuple(batch["stock_x"].shape),(8,60,6))
                self.assertEqual(tuple(batch["factor_x"].shape),(8,12))
                self.assertEqual(tuple(batch["fundamental_x"].shape),(8,4,6))
                torch.testing.assert_close(batch["target_return"],batch[f"return_{h}d"])
                self.assertTrue(batch["prediction_horizon"].eq(h).all())
                if h!=60:self.assertNotIn("return_60d",batch)
                selected={k:v for k,v in batch.items() if k not in ("target_return",f"return_{h}d","target_end_date","prediction_horizon")}
                if reference is None:reference=selected
                else:
                    for k,v in selected.items():
                        if isinstance(v,torch.Tensor):torch.testing.assert_close(v,reference[k],rtol=0,atol=0,equal_nan=True)
                        else:self.assertEqual(v,reference[k])
            legacy=FundamentalV2Dataset(commodity="copper",split=split)
            independent=FundamentalV2Dataset(commodity="copper",split=split,prediction_horizon=60,sample_mode="independent")
            self.assertEqual(len(legacy),len(independent))
            for i in (0,len(legacy)-1):
                for k,v in legacy[i].items():
                    if isinstance(v,torch.Tensor):torch.testing.assert_close(v,independent[i][k],rtol=0,atol=0,equal_nan=True)
                    else:self.assertEqual(v,independent[i][k])

    def test_short_horizon_new_anchors_and_training_read_interface(self):
        from models.commodity.round1 import BatchedDataset
        from models.commodity.trainer import Trainer,make_loader
        from models.commodity.runner import read_config
        ds=FundamentalV2Dataset(commodity="copper",split="validation",prediction_horizon=5,sample_mode="independent")
        legacy=FundamentalV2Dataset(commodity="copper",split="validation")
        self.assertGreater(ds.samples_frame.trade_date.max(),legacy.samples_frame.trade_date.max())
        row=ds[-1]
        self.assertTrue((row["fundamental_feature_available_from"]<=date_code(row["trade_date"])).all())
        fast=BatchedDataset(ds);fast.verify()
        config=read_config("config/commodity_models.yaml")
        config.update(prediction_horizon=5,sample_mode="independent")
        config["training"]["device"]="cpu"
        loader=make_loader(config,"copper","validation")
        batch=next(iter(loader))
        with tempfile.TemporaryDirectory() as directory:
            trainer=Trainer(config,"copper","full_model",directory)
            # Pure inference only. Verify the future training interface consumes the selected target.
            with torch.inference_mode():
                predictions,targets=trainer._batch(batch)
            torch.testing.assert_close(targets[:,0],batch["return_5d"])
            self.assertEqual(predictions.shape,targets.shape)
        with self.assertRaises(ValueError):
            FundamentalV2Dataset(commodity="copper",prediction_horizon=7)

    def test_source_artifacts_unchanged(self):
        self.assertTrue(all(hash_file(Path(p))==h for p,h in self.manifest["frozen_input_sha256"].items()))


if __name__=="__main__":
    unittest.main()

"""Audit the persisted V2 Dataset, independently checking every PIT field selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data.commodity.build_fundamental_v2_dataset import R, STAGE, FACTOR, V1, FUND, KEYS, DATES, hash_file
from data.commodity.fundamental_v2_dataset import (
    DEFAULT_ROOT, MARKET_COLUMNS, RAW_FIELDS, COMPONENTS, FEATURE_COLUMNS, date_code, FundamentalV2Dataset)
from data.commodity.fundamental_dataset import FourBranchCommodityDataset
from data.commodity.preprocessing import TrainOnlyScaler
from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor

def audit(out=DEFAULT_ROOT):
    out=Path(out)
    manifest=json.loads((out/"manifest.json").read_text())
    samples=pd.read_parquet(out/"labels.parquet")
    market=pd.read_parquet(out/"features.parquet")
    anchors=pd.read_parquet(out/"fundamental_anchors.parquet")
    events=pd.read_parquet(out/"fundamental_events.parquet")
    windows=dict(np.load(out/"fundamental_windows.npz"))
    v1mask=np.load(out/"v1_mask_comparison.npz")["mask"]
    raw=windows["raw"]
    ids=windows["source_ids"]
    mask=np.isfinite(raw)
    assert events.event_id.equals(pd.Series(np.arange(len(events)),name="event_id"))
    assert np.array_equal(anchors.fundamental_index,np.arange(len(anchors)))
    assert samples[DATES].equals(anchors.iloc[samples.fundamental_index][DATES].reset_index(drop=True))
    dates=anchors.trade_date.map(date_code).to_numpy()
    event_days=events.available_from.map(date_code).to_numpy()
    event_anns=events.announcement_date.map(date_code).to_numpy()
    assert (event_days>event_anns).all()
    assert (windows["available"]<=dates[:,None,None]).all()
    assert (windows["announced"]<dates[:,None,None]).all()
    assert (windows["periods"]<=dates[:,None]).all()
    assert np.array_equal(mask,windows["available"]>0)
    assert np.array_equal(mask,windows["announced"]>0)
    # Independent binary search over each field-version series, including null revisions.
    for ticker,g in anchors.groupby("ticker"):
        e=events[events.ticker.eq(ticker)].copy()
        a=g.index.to_numpy()
        trading=dates[a]
        periods=windows["periods"][a]
        e["period_code"]=e.report_period.map(date_code)
        expected=np.zeros(len(a),np.int32)
        for row in e.itertuples():
            visible=trading>=date_code(row.available_from)
            expected[visible]=np.maximum(expected[visible],row.period_code)
        assert np.array_equal(periods[:,-1],expected)
        for s in range(3):
            p=periods[:,s];q=periods[:,s+1]
            assert ((p==0)&(q==0) | (pd.to_datetime(pd.Series(p).replace(0,np.nan).astype("Int64").astype(str),format="%Y%m%d",errors="coerce").dt.to_period("Q")+1==
                    pd.to_datetime(pd.Series(q).replace(0,np.nan).astype("Int64").astype(str),format="%Y%m%d",errors="coerce").dt.to_period("Q"))).all()
        by={(period,field):x.sort_values(["available_from","announcement_date","version_id"]) for (period,field),x in e.groupby(["period_code","field"])}
        for slot in range(4):
            for period in np.unique(periods[:,slot]):
                ix=np.flatnonzero(periods[:,slot]==period)
                for j,field in enumerate(RAW_FIELDS):
                    series=by.get((period,field))
                    expected_ids=np.full(len(ix),-1,dtype=np.int32)
                    if series is not None:
                        d=series.available_from.map(date_code).to_numpy()
                        loc=np.searchsorted(d,trading[ix],side="right")-1
                        valid=loc>=0
                        expected_ids[valid]=series.event_id.to_numpy()[loc[valid]]
                    assert np.array_equal(ids[a[ix],slot,j],expected_ids), (ticker,period,field)
    selected=np.where(ids>=0,events.value.to_numpy()[ids.clip(min=0)],np.nan)
    def ratio(a,b,nonnegative=False):
        valid=np.isfinite(a)&np.isfinite(b)&(b>0)
        if nonnegative:valid&=a>=0
        return np.divide(a,b,out=np.full_like(a,np.nan),where=valid)
    e=np.moveaxis(selected,2,0)
    independent=np.stack([e[0],ratio(e[1]-e[2],e[1]),ratio(e[3],e[1]),
                  ratio(e[4],e[5],True),ratio(e[6],e[7],True),ratio(e[8],e[7],True)],axis=2)
    np.testing.assert_allclose(raw,independent,equal_nan=True,rtol=1e-12)
    for f,components in enumerate(COMPONENTS):
        component_ids=ids[:,:,list(components)]
        assert (component_ids[mask[:,:,f]]>=0).all()
        a=np.max(event_days[component_ids.clip(min=0)],axis=2)
        b=np.max(event_anns[component_ids.clip(min=0)],axis=2)
        assert np.array_equal(windows["available"][:,:,f][mask[:,:,f]],a[mask[:,:,f]])
        assert np.array_equal(windows["announced"][:,:,f][mask[:,:,f]],b[mask[:,:,f]])
    print("PIT all anchors checked",len(anchors),flush=True)
    old=pd.read_parquet(STAGE/"features.parquet")
    old=old.sort_values(["commodity","ticker","trade_date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(market[KEYS+list(MARKET_COLUMNS)],old[KEYS+list(MARKET_COLUMNS)])
    oldfactor=pd.read_parquet(FACTOR/"factor_features_v2.parquet")
    cols=manifest["factor_columns"]
    compared=market[DATES+cols].merge(oldfactor,on=DATES,how="left",suffixes=("_new","_old"))
    for col in cols:
        np.testing.assert_allclose(compared[col+"_new"].to_numpy(float),compared[col+"_old"].to_numpy(float),equal_nan=True)
    # Actual 60-session input windows and independently recomputed forward adjusted returns.
    calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values())
    pos=sessions.get_indexer(market.trade_date)
    starts=samples.window_start.to_numpy()
    ends=samples.window_stop.to_numpy()-1
    assert np.all(ends-starts==59)
    assert np.all(pos[ends]-pos[starts]==59)
    assert np.array_equal(market.iloc[ends].trade_date.to_numpy(),samples.trade_date.to_numpy())
    assert np.array_equal(market.iloc[starts].ticker.to_numpy(),samples.ticker.to_numpy())
    assert np.array_equal(market.iloc[ends].ticker.to_numpy(),samples.ticker.to_numpy())
    assert np.array_equal(market.iloc[starts].commodity.to_numpy(),samples.commodity.to_numpy())
    assert np.array_equal(market.iloc[ends].commodity.to_numpy(),samples.commodity.to_numpy())
    assert (sessions.get_indexer(samples.target_end_date)-sessions.get_indexer(samples.trade_date)==60).all()
    for split,(start,end) in manifest["split_bounds"].items():
        g=samples[samples.split.eq(split)]
        assert g.trade_date.between(start,end).all() and g.target_end_date.between(start,end).all()
    bars=pd.read_parquet(R/"stock_inputs/stock_daily_bar.parquet")
    factors=pd.read_parquet(R/"stock_inputs/stock_adjust_factor.parquet")
    for ticker,g in samples.groupby("ticker"):
        bar=bars[bars.ticker.eq(ticker)].copy()
        bar.trade_date=pd.to_datetime(bar.trade_date)
        bar=bar.set_index("trade_date").reindex(sessions)
        f=factors[factors.ticker.eq(ticker)].copy()
        f.effective_date=pd.to_datetime(f.effective_date)
        adj=bar.close.astype(float)*f.sort_values("effective_date").set_index("effective_date").backward_factor.reindex(sessions,method="ffill")
        np.testing.assert_allclose(adj.reindex(g.target_end_date).to_numpy()/adj.reindex(g.trade_date).to_numpy()-1,g.return_60d,rtol=1e-12,atol=1e-12)
        assert bar.trade_status.reindex(g.trade_date).eq(1).all() and bar.trade_status.reindex(g.target_end_date).eq(1).all()
    # Refit only the chosen training population and compare the persisted scaler.
    prep=out/"preprocessing"
    train=samples[samples.split.eq("train")]
    used=np.zeros(len(market),bool)
    for a,b in zip(train.window_start,train.window_stop):
        used[a:b]=True
    fitrows=market[used&market.trade_date.between(*manifest["split_bounds"]["train"])]
    for commodity,g in fitrows.groupby("commodity"):
        current=TrainOnlyScaler.load(prep/f"{commodity}_scaler.json")
        fit=TrainOnlyScaler.fit(g,MARKET_COLUMNS,*manifest["split_bounds"]["train"])
        np.testing.assert_allclose(current.mean,fit.mean)
        np.testing.assert_allclose(current.scale,fit.scale)
        assert len(g)==manifest["train_market_fit_rows"][commodity]
    trainfactor=oldfactor.merge(train[DATES].drop_duplicates(),on=DATES,how="inner")
    factor=FactorV2Preprocessor.load(prep/"factor_scaler.json")
    fit=FactorV2Preprocessor.fit(trainfactor,cols,*manifest["split_bounds"]["train"])
    for prop in ("lower","upper","mean","scale"):np.testing.assert_allclose(getattr(factor,prop),getattr(fit,prop))
    params=json.loads((prep/"fundamental_scaler.json").read_text())["parameters"]
    trainids=np.sort(train.fundamental_index.unique())
    assert anchors.iloc[trainids].trade_date.between(*manifest["split_bounds"]["train"]).all()
    for f,name in enumerate(FEATURE_COLUMNS):
        vals=pd.DataFrame({"ticker":np.repeat(anchors.iloc[trainids].ticker.to_numpy(),4),
                           "period":windows["periods"][trainids].ravel(),"value":raw[trainids,:,f].ravel()})
        for j,c in enumerate(COMPONENTS[f]):vals[f"version_{j}"]=ids[trainids,:,c].ravel()
        x=vals.dropna().drop_duplicates().value.to_numpy()
        lo,hi=np.quantile(x,[.01,.99]);clip=np.clip(x,lo,hi)
        np.testing.assert_allclose([lo,hi,clip.mean(),clip.std() or 1.],
                        [params[name][k] for k in ("lower","upper","mean","scale")])
        assert len(x)==params[name]["train_count"]
    print("label and scaler checks passed",flush=True)
    # Full-population masks for every sample, using exact physical offsets.
    missing={}
    for k,columns in [("commodity",MARKET_COLUMNS[:4]),("stock",MARKET_COLUMNS[4:])]:
        bad=~np.isfinite(market[list(columns)].to_numpy(np.float32))
        c=np.vstack([np.zeros((1,len(columns)),dtype=int),np.cumsum(bad,axis=0)])
        missing[k]=(c[ends+1]-c[starts]).sum(axis=1)/(60*len(columns))
    missing["factor"]=(~np.isfinite(market.iloc[ends][cols].to_numpy(float))).mean(axis=1)
    m=mask[samples.fundamental_index]
    oldm=v1mask[samples.fundamental_index]
    missing["fundamental"]=(~m).mean(axis=(1,2))
    missing["fundamental_v1"]=(~oldm).mean(axis=(1,2))
    stats=samples[KEYS+["split","target_end_date"]].copy()
    for k,v in missing.items():stats[k+"_missing_rate"]=v
    for f,name in enumerate(FEATURE_COLUMNS):
        stats[name]=(~m[:,:,f]).mean(axis=1)
        stats[name+"_v1"]=(~oldm[:,:,f]).mean(axis=1)
    stats.to_parquet(out/"sample_quality.parquet",index=False)
    # Actual readers for all 24 commodity/split combinations and exact V1 key comparison.
    batches=0
    for (commodity,split),g in samples.groupby(["commodity","split"]):
        v2=FundamentalV2Dataset(out,commodity,split)
        v1=FourBranchCommodityDataset(commodity=commodity,split=split)
        oldkeys={(x[0],pd.Timestamp(x[4])):i for i,x in enumerate(v1.samples) if pd.Timestamp(x[4])>=pd.Timestamp("2021-01-01")}
        assert set(oldkeys)==set(zip(g.ticker,g.trade_date))
        assert len(v2)==len(g)
        batch=next(iter(DataLoader(v2,batch_size=8)))
        for branch,shape in manifest["tensor_shapes"].items():
            assert list(batch[branch+"_x"].shape[1:])==shape
            assert batch[branch+"_x"].isfinite().all()
            assert batch[branch+"_mask"].dtype==__import__("torch").bool
            assert (batch[branch+"_x"][~batch[branch+"_mask"]]==0).all()
        for i in [0,len(v2)//2,len(v2)-1]:
            item=v2[i]
            prior=v1[oldkeys[(item["ticker"],pd.Timestamp(item["trade_date"]))]]
            assert np.array_equal(item["fundamental_mask"].numpy(),mask[v2.samples[i].fundamental_index])
            assert np.array_equal(prior["fundamental_mask"].numpy(),v1mask[v2.samples[i].fundamental_index])
            assert np.array_equal(item["commodity_raw_x"].numpy(),prior["commodity_raw_x"].numpy())
            assert np.array_equal(item["stock_raw_x"].numpy(),prior["stock_raw_x"].numpy())
            assert item["return_60d"].item()==prior["return_60d"].item()
        batches+=1
        print("reader",commodity,split,len(v2),flush=True)
    assert all(hash_file(Path(p))==sha for p,sha in manifest["frozen_sha256"].items())
    result={"passed":True,"full_pit_anchors":len(anchors),"raw_field_slots":int(ids.size),
            "samples":len(samples),"loader_batches":batches,"v1_keys_equal":True,
            "label_recompute_mismatch":0,"future_pit_count":0,"cross_split_label_count":0}
    (out/"audit.json").write_text(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    print(audit())

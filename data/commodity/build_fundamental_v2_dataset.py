"""Build the isolated 2021–2025 Fundamental V2 ranking Dataset."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.commodity.fundamental_v1 import FEATURE_COLUMNS
from data.commodity.fundamental_v2_dataset import (
    DEFAULT_ROOT, MARKET_COLUMNS, RAW_FIELDS, COMPONENTS, build_fundamental_windows,
    date_code, fundamental_values, FundamentalV2Dataset)
from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor
from data.commodity.preprocessing import TrainOnlyScaler

R=Path("data/commodity")
STAGE=R/"stage2_initial"
FACTOR=R/"factor_v2"
FUND=R/"fundamental_v2"
V1=R/"fundamental_v1"
KEYS=["ticker","commodity","trade_date"]
DATES=["ticker","trade_date"]

def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def old_mask(anchors, reports):
    """Reproduce the V1 Dataset mask for exactly the same stock/date anchors."""
    result=np.zeros((len(anchors),4,6),bool)
    for ticker,g in anchors.groupby("ticker"):
        r=reports[reports.ticker.eq(ticker)].sort_values("quarter_id")
        if r.empty:
            continue
        values=r[list(FEATURE_COLUMNS)].to_numpy(float)
        dates=r[[f"{c}_available_from" for c in FEATURE_COLUMNS]].to_numpy(dtype="datetime64[ns]")
        days=g.trade_date.to_numpy(dtype="datetime64[ns]")
        visible=np.isfinite(values)[None,:,:] & (dates[None,:,:]<=days[:,None,None])
        quarters=r.quarter_id.to_numpy()
        newest=np.where(visible.any(axis=2),quarters[None,:],-1).max(axis=1)
        for slot in range(4):
            target=newest-3+slot
            pos=np.searchsorted(quarters,target)
            valid=(pos<len(quarters)) & (quarters[np.minimum(pos,len(quarters)-1)]==target)
            result[g.index[valid],slot]=visible[np.flatnonzero(valid),pos[valid]]
    return result

def fit_fundamental(anchors, windows, train_anchors, output):
    params={}
    for f,name in enumerate(FEATURE_COLUMNS):
        # Equal weight per distinct visible report/feature component-version combination.
        records=pd.DataFrame({"ticker":np.repeat(anchors.ticker.to_numpy()[train_anchors],4),
                    "period":windows["periods"][train_anchors].ravel(),
                    "value":windows["raw"][train_anchors,:,f].ravel()})
        for j,component in enumerate(COMPONENTS[f]):
            records[f"event_{j}"]=windows["source_ids"][train_anchors,:,component].ravel()
        valid=records.dropna(subset=["value"]).drop_duplicates()
        x=valid.value.to_numpy()
        low,high=np.quantile(x,[.01,.99])
        y=np.clip(x,low,high)
        params[name]={"lower":float(low),"upper":float(high),"mean":float(y.mean()),
                      "scale":float(y.std()) or 1.,"train_count":len(x)}
    (output/"fundamental_scaler.json").write_text(json.dumps({
        "train_start":"2021-01-01","train_end":"2023-12-31","parameters":params,
        "fit_population":"unique feature component-version combinations visible in actual Train windows"},indent=2))

def build(out=DEFAULT_ROOT):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    preprocessing=out/"preprocessing"
    preprocessing.mkdir(exist_ok=True)
    frozen=[STAGE/"features.parquet",STAGE/"labels.parquet",STAGE/"manifest.json",
            FACTOR/"factor_features_v2.parquet",FACTOR/"factor_feature_manifest.json",
            V1/"fundamental_v1.parquet",V1/"fundamental_v1_scaler.json",FUND/"fundamental_v2_pit_fields.parquet"]
    before={str(p):hash_file(p) for p in frozen}
    manifest=json.loads((STAGE/"manifest.json").read_text())
    bounds=manifest["split_bounds"]
    bounds["train"][0]="2021-01-01"
    factor_columns=json.loads((FACTOR/"factor_feature_manifest.json").read_text())["factor_columns"]
    old=pd.read_parquet(STAGE/"features.parquet")
    factors=pd.read_parquet(FACTOR/"factor_features_v2.parquet")
    labels=pd.read_parquet(STAGE/"labels.parquet")
    event=pd.read_parquet(FUND/"fundamental_v2_pit_fields.parquet").sort_values(
        ["ticker","report_period","field","announcement_date","version_id"]).reset_index(drop=True)
    assert event.value.notna().equals(event.verification_status.eq("verified"))
    assert not event.duplicated(["ticker","report_period","field","announcement_date"]).any()
    assert (event.available_from>event.announcement_date).all()
    assert set(event.field)==set(RAW_FIELDS)
    market=old[KEYS+["active","mapping_pit_verified"]+list(MARKET_COLUMNS)].merge(
        factors,on=DATES,how="left",validate="many_to_one",indicator=True)
    assert market.loc[market.active,"_merge"].eq("both").all()
    market=market.drop(columns="_merge").sort_values(["commodity","ticker","trade_date"]).reset_index(drop=True)
    assert not market.duplicated(KEYS).any()
    # Same eligibility as CommodityRankingDataset Factor V2, using 60 active, finite stock rows.
    eligible=[]
    for _,g in market.groupby(["commodity","ticker"],sort=False):
        valid=g.active.to_numpy() & np.isfinite(g[list(MARKET_COLUMNS[4:])].to_numpy(dtype=np.float32)).all(axis=1)
        ends=np.flatnonzero(pd.Series(valid).rolling(60,min_periods=60).sum().eq(60).to_numpy())
        a=g.iloc[ends][KEYS].copy()
        a["window_start"]=g.index[ends]-59
        a["window_stop"]=g.index[ends]+1
        eligible.append(a)
    full=labels.merge(pd.concat(eligible),on=KEYS,how="inner",validate="one_to_one")
    assert len(full)==87141, f"Original V1 Dataset sample count changed: {len(full)}"
    samples=full[full.trade_date.ge("2021-01-01")].sort_values(["commodity","split","trade_date","ticker"]).reset_index(drop=True)
    assert not samples.duplicated(KEYS).any()
    for split,(start,end) in bounds.items():
        s=samples[samples.split.eq(split)]
        assert s.trade_date.between(start,end).all() and s.target_end_date.between(start,end).all()
    assert samples.valid_for_split.all() and not samples.cross_split_boundary.any()
    calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values())
    assert ((sessions.get_indexer(samples.target_end_date)-sessions.get_indexer(samples.trade_date))==60).all()
    assert samples.target_end_date.equals(samples.label_end_date)
    anchors=samples[DATES].drop_duplicates().sort_values(DATES).reset_index(drop=True)
    anchors["fundamental_index"]=anchors.index
    samples=samples.merge(anchors,on=DATES,how="left",validate="many_to_one")
    print("samples",samples.groupby("split").size().to_dict(),"unique stock/date",len(anchors),flush=True)
    windows=build_fundamental_windows(anchors,event)
    train=samples[samples.split.eq("train")]
    train_anchors=np.sort(train.fundamental_index.unique())
    fit_fundamental(anchors,windows,train_anchors,preprocessing)
    # Fit market on unique physical rows of actual Train windows, excluding 2020 warm-up.
    used=np.zeros(len(market)+1,dtype=np.int32)
    np.add.at(used,train.window_start.to_numpy(),1)
    np.add.at(used,train.window_stop.to_numpy(),-1)
    used=np.cumsum(used[:-1])>0
    fit_rows=market.loc[used & market.trade_date.between(*bounds["train"])]
    fit_counts={}
    for commodity,g in fit_rows.groupby("commodity"):
        scaler=TrainOnlyScaler.fit(g,MARKET_COLUMNS,*bounds["train"])
        scaler.save(preprocessing/f"{commodity}_scaler.json")
        fit_counts[commodity]=len(g)
    train_factor=factors.merge(train[DATES].drop_duplicates(),on=DATES,how="inner",validate="one_to_one")
    FactorV2Preprocessor.fit(train_factor,factor_columns,*bounds["train"]).save(preprocessing/"factor_scaler.json")
    v1mask=old_mask(anchors,pd.read_parquet(V1/"fundamental_v1.parquet"))
    np.savez_compressed(out/"fundamental_windows.npz",**windows)
    anchors.to_parquet(out/"fundamental_anchors.parquet",index=False)
    event.assign(event_id=event.index).to_parquet(out/"fundamental_events.parquet",index=False)
    samples.to_parquet(out/"labels.parquet",index=False)
    market.to_parquet(out/"features.parquet",index=False)
    manifest={"version":"fundamental_v2","split_bounds":bounds,"window":60,"horizon_market_sessions":60,
        "market_columns":list(MARKET_COLUMNS),"factor_columns":factor_columns,"fundamental_columns":list(FEATURE_COLUMNS),
        "raw_fields":list(RAW_FIELDS),"tensor_shapes":{"commodity":[60,4],"stock":[60,6],"factor":[12],"fundamental":[4,6]},
        "sample_count":len(samples),"original_sample_count":len(full),"removed_2020":len(full)-len(samples),
        "train_market_fit_rows":fit_counts,"train_factor_fit_rows":len(train_factor),"train_fundamental_fit_anchors":len(train_anchors),
        "frozen_sha256":before,"mapping_point_in_time_verified":False}
    assert before=={str(p):hash_file(p) for p in frozen}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    np.savez_compressed(out/"v1_mask_comparison.npz",mask=v1mask)
    print("built",out,flush=True)
    return manifest

if __name__=="__main__":
    build()

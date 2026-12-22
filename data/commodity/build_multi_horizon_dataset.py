"""Expand label horizons without modifying the frozen Fundamental V2 inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.commodity.build_fundamental_v2_dataset import hash_file
from data.commodity.fundamental_v2_dataset import (
    DEFAULT_ROOT, MULTI_HORIZON_ROOT, PREDICTION_HORIZONS, MARKET_COLUMNS,
    build_fundamental_windows, date_code,
)

R=Path("data/commodity")
KEYS=["ticker","commodity","trade_date"]
STOCK_DATE=["ticker","trade_date"]
HORIZONS=PREDICTION_HORIZONS


def build_labels(source, sessions, bounds):
    """Same 60-session input eligibility and adjusted-close label rules as V2."""
    market=pd.read_parquet(source/"features.parquet")
    bars=pd.read_parquet(R/"stock_inputs/stock_daily_bar.parquet",columns=["ticker","trade_date","close","trade_status"])
    factors=pd.read_parquet(R/"stock_inputs/stock_adjust_factor.parquet",columns=["ticker","effective_date","backward_factor"])
    mapping=pd.read_parquet(R/"commodity_stock_mapping_initial.parquet").set_index(["commodity","ticker"])
    assert mapping.index.is_unique
    bars.trade_date=pd.to_datetime(bars.trade_date)
    factors.effective_date=pd.to_datetime(factors.effective_date)
    by_stock={}
    for ticker,g in bars.groupby("ticker"):
        bar=g.set_index("trade_date").reindex(sessions)
        factor=factors[factors.ticker.eq(ticker)].sort_values("effective_date").set_index("effective_date").backward_factor
        adjusted=(pd.to_numeric(bar.close,errors="coerce")*factor.reindex(sessions,method="ffill")).to_numpy(float)
        active=bar.trade_status.eq(1).to_numpy(bool,na_value=False)
        by_stock[ticker]=(adjusted,active)
    result=[]
    for (commodity,ticker),g in market.groupby(["commodity","ticker"],sort=False):
        g=g.sort_values("trade_date")
        valid=g.active.to_numpy(bool)&np.isfinite(g[list(MARKET_COLUMNS[4:])].to_numpy(np.float32)).all(axis=1)
        ends=np.flatnonzero(pd.Series(valid).rolling(60,min_periods=60).sum().eq(60).to_numpy())
        if not len(ends):
            continue
        dates=pd.DatetimeIndex(g.iloc[ends].trade_date)
        positions=sessions.get_indexer(dates)
        starts=g.index.to_numpy()[ends-59]
        stops=g.index.to_numpy()[ends]+1
        assert (positions>=0).all() and (stops-starts==60).all()
        assert np.all(sessions.get_indexer(market.iloc[starts].trade_date)+59==positions)
        adjusted,active=by_stock[ticker]
        link=mapping.loc[commodity,ticker]
        valid_from,valid_to=pd.Timestamp(link.valid_from),pd.Timestamp(link.valid_to)
        for h in HORIZONS:
            future=positions+h
            in_calendar=future<len(sessions)
            safe=future.clip(max=len(sessions)-1)
            target_end=sessions[safe]
            a,b=adjusted[positions],adjusted[safe]
            ok=(in_calendar&active[positions]&active[safe]&np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)&
                (dates>=valid_from)&(target_end<valid_to))
            for split,(start,end) in bounds.items():
                use=ok&(dates>=start)&(dates<=end)&(target_end>=start)&(target_end<=end)
                if not use.any():
                    continue
                result.append(pd.DataFrame({
                    "ticker":ticker,"commodity":commodity,"trade_date":dates[use],
                    "target_end_date":target_end[use],"target_return":b[use]/a[use]-1,
                    "prediction_horizon":h,"split":split,"window_start":starts[use],"window_stop":stops[use],
                }))
    labels=pd.concat(result,ignore_index=True)
    labels["label_end_date"]=labels.target_end_date
    assert not labels.duplicated(KEYS+["prediction_horizon"]).any()
    assert np.isfinite(labels.target_return).all()
    assert (sessions.get_indexer(labels.target_end_date)-sessions.get_indexer(labels.trade_date)==labels.prediction_horizon).all()
    for split,(start,end) in bounds.items():
        group=labels[labels.split.eq(split)]
        assert group.trade_date.between(start,end).all() and group.target_end_date.between(start,end).all()
    count=labels.groupby(KEYS).prediction_horizon.transform("nunique")
    labels["common"]=count.eq(len(HORIZONS))
    return labels.sort_values(["prediction_horizon","commodity","split","trade_date","ticker"]).reset_index(drop=True)


def verify_original(source,labels):
    old=pd.read_parquet(source/"labels.parquet")
    new=labels[labels.prediction_horizon.eq(60)]
    match=old.merge(new,on=KEYS,how="outer",indicator=True,validate="one_to_one",suffixes=("_old","_new"))
    assert match._merge.eq("both").all(),match._merge.value_counts()
    for col in ("split","target_end_date","window_start","window_stop"):
        assert match[col+"_old"].eq(match[col+"_new"]).all(),col
    np.testing.assert_array_equal(match.return_60d,match.target_return)
    print(f"Verified exact equality of {len(old):,} original 60-session labels",flush=True)


def build(source=DEFAULT_ROOT,out=MULTI_HORIZON_ROOT):
    source,out=Path(source),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    frozen=[source/name for name in ("manifest.json","features.parquet","labels.parquet",
                                     "fundamental_windows.npz","fundamental_anchors.parquet","fundamental_events.parquet")]
    frozen.extend(sorted((source/"preprocessing").glob("*.json")))
    before={str(p):hash_file(p) for p in frozen}
    manifest=json.loads((source/"manifest.json").read_text())
    calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values())
    labels=build_labels(source,sessions,manifest["split_bounds"])
    verify_original(source,labels)
    anchors=labels[STOCK_DATE].drop_duplicates().sort_values(STOCK_DATE).reset_index(drop=True)
    anchors["fundamental_index"]=anchors.index
    events=pd.read_parquet(source/"fundamental_events.parquet")
    assert np.array_equal(events.event_id,np.arange(len(events)))
    windows=build_fundamental_windows(anchors,events)
    old_anchors=pd.read_parquet(source/"fundamental_anchors.parquet")
    match=old_anchors.merge(anchors,on=STOCK_DATE,how="left",validate="one_to_one",suffixes=("_old","_new"))
    assert match.fundamental_index_new.notna().all()
    with np.load(source/"fundamental_windows.npz") as previous:
        for key,new in windows.items():
            np.testing.assert_array_equal(previous[key][match.fundamental_index_old],new[match.fundamental_index_new])
    dates=anchors.trade_date.map(date_code).to_numpy()
    assert (windows["available"]<=dates[:,None,None]).all()
    assert (windows["announced"]<dates[:,None,None]).all()
    labels=labels.merge(anchors,on=STOCK_DATE,how="left",validate="many_to_one")
    print(f"PIT windows identical on {len(old_anchors):,} old anchors; {len(anchors):,} total",flush=True)
    common=labels[labels.common]
    assert common.groupby(KEYS).prediction_horizon.nunique().eq(len(HORIZONS)).all()
    counts=[]
    overall=[]
    def summarize(g):
        values=g.target_return
        row={"samples":len(g),"stocks":g.ticker.nunique(),"prediction_dates":g.trade_date.nunique(),
             "mean":values.mean(),"std":values.std(ddof=1)}
        for p in [0,.01,.05,.25,.5,.75,.95,.99,1]:
            row[f"p{int(p*100):02d}"]=values.quantile(p)
        return row
    for mode,table in [("common",common),("independent",labels)]:
        for (h,split),g in table.groupby(["prediction_horizon","split"]):
            counts.append({"sample_mode":mode,"prediction_horizon":h,"split":split,**summarize(g)})
        for h,g in table.groupby("prediction_horizon"):
            overall.append({"sample_mode":mode,"prediction_horizon":h,**summarize(g)})
    np.savez_compressed(out/"fundamental_windows.npz",**windows)
    anchors.to_parquet(out/"fundamental_anchors.parquet",index=False)
    labels.to_parquet(out/"labels.parquet",index=False)
    pd.DataFrame(counts).to_csv(out/"label_statistics.csv",index=False)
    pd.DataFrame(overall).to_csv(out/"overall_label_statistics.csv",index=False)
    assert before=={str(p):hash_file(p) for p in frozen}
    (out/"manifest.json").write_text(json.dumps({
        "version":"fundamental_v2_multi_horizon","source_root":str(source),
        "prediction_horizons":list(HORIZONS),"default_sample_mode":"common",
        "split_bounds":manifest["split_bounds"],"window":60,
        "normalization":"same frozen V2 train-only scalers; never refit",
        "target":"adjusted close at t+h / adjusted close at t - 1",
        "common_keys":int(len(common)//len(HORIZONS)),
        "distinct_stock_date_anchors":len(anchors),
        "original_60_labels_exact":True,"original_pit_windows_exact":True,
        "frozen_input_sha256":before,
    },indent=2))
    print(pd.DataFrame(counts).pivot(index=["sample_mode","prediction_horizon"],columns="split",values="samples"))
    return out

if __name__=="__main__":
    build()

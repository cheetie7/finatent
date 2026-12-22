"""Descriptive lead/lag correlations with the frozen commodity universe, through 2024."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

R=Path("data/commodity")
OUT=Path("experiments/commodity_v2/lead_lag")
V2=R/"fundamental_v2/dataset"
COMMODITIES=["brent","coking_coal","copper","crude_sc","gold","lead","natural_gas","zinc"]
ENERGY={"brent","coking_coal","crude_sc","natural_gas"}
HISTORY=[5,10,20,40,60,120]
FUTURE=[5,10,20,40,60]
PERIODS={"Train 2021-2023":("2021-01-01","2023-12-31"),
         "2021":("2021-01-01","2021-12-31"),"2022":("2022-01-01","2022-12-31"),
         "2023":("2023-01-01","2023-12-31"),"Validation 2024":("2024-01-01","2024-12-31")}
STOCK_FIELDS=["stock_return_1d","stock_return_20d","stock_return_60d","stock_volatility_20d","log_amount","turnover"]


def market_calendar():
    calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values().unique())
    return sessions[(sessions>="2019-12-01")&(sessions<="2024-12-31")]


def commodity_history(sessions):
    """Same-day realized returns, and identical returns shifted to the next market session."""
    roll=pd.read_parquet(R/"issue_resolution/continuous_returns.parquet",columns=["commodity","trade_date","return_1d"])
    roll=roll[roll.trade_date.le("2024-12-31")]
    audited=pd.read_parquet(R/"issue_resolution/commodity_features_rollover_fixed.parquet")
    audited=audited[audited.trade_date.between("2021-01-01","2024-12-31")]
    out={}
    sources=[]
    for c in COMMODITIES:
        frame=pd.DataFrame(index=sessions)
        if c in set(roll.commodity):
            g=roll[roll.commodity.eq(c)].set_index("trade_date").sort_index()
            assert g.index.equals(sessions),c
            for h in HISTORY:
                frame[f"concurrent_{h}"]=(1+g.return_1d).rolling(h,min_periods=h).apply(np.prod,raw=True)-1
            # Check reconstructed predictor features exactly match the already frozen rollover-fix output.
            for h in (20,60):
                reference=audited[audited.commodity.eq(c)].set_index("trade_date")[f"commodity_return_{h}d"]
                np.testing.assert_allclose(frame[f"concurrent_{h}"].shift(1).reindex(reference.index),reference,
                                           atol=1e-12,rtol=1e-12,equal_nan=True)
            source="issue_resolution/continuous_returns.parquet, Rule A, same-contract close-to-close returns"
        else:
            # Preserve the original Stage2 spot-price alignment to A-share sessions.
            raw=pd.read_parquet(R/"prices"/f"{c}.parquet")
            raw.trade_date=pd.to_datetime(raw.trade_date)
            raw.available_from=pd.to_datetime(raw.available_from)
            raw=raw[raw.trade_date.le("2024-12-31")].set_index("trade_date").sort_index()
            price=pd.to_numeric(raw.raw_price,errors="coerce").where(raw.available_from<=raw.index)
            price=price.reindex(sessions).ffill()
            for h in HISTORY:
                frame[f"concurrent_{h}"]=price.pct_change(h,fill_method=None)
            source=f"prices/{c}.parquet, EIA spot, original Stage2 A-share alignment"
        for h in HISTORY:
            frame[f"historical_{h}"]=frame[f"concurrent_{h}"].shift(1)
        frame["commodity_source_end"]=pd.Series(sessions,index=sessions).shift(1)
        assert (frame.commodity_source_end.dropna()<frame.commodity_source_end.dropna().index).all()
        out[c]=frame
        sources.append({"commodity":c,"category":"energy" if c in ENERGY else "metal","price_source":source})
    return out,pd.DataFrame(sources)


def stock_returns(sessions):
    """Use V2's existing 60-session eligibility and reconstruct each horizon's original label logic."""
    bars=pd.read_parquet(R/"stock_inputs/stock_daily_bar.parquet",columns=["ticker","trade_date","close","trade_status"])
    factors=pd.read_parquet(R/"stock_inputs/stock_adjust_factor.parquet",columns=["ticker","effective_date","backward_factor"])
    mapping=pd.read_parquet(R/"commodity_stock_mapping_initial.parquet")
    features=pd.read_parquet(V2/"features.parquet",columns=["ticker","commodity","trade_date","active",*STOCK_FIELDS])
    features=features[features.trade_date.le("2024-12-31")]
    bars.trade_date=pd.to_datetime(bars.trade_date)
    factors.effective_date=pd.to_datetime(factors.effective_date)
    bars=bars[bars.trade_date.le("2024-12-31")]
    factors=factors[factors.effective_date.le("2024-12-31")]
    mapping=mapping.set_index(["commodity","ticker"])
    assert mapping.index.is_unique
    by_stock={}
    for ticker,bar in bars.groupby("ticker"):
        bar=bar.set_index("trade_date").reindex(sessions)
        adj_factor=factors[factors.ticker.eq(ticker)].set_index("effective_date").sort_index().backward_factor
        adjusted=pd.to_numeric(bar.close,errors="coerce")*adj_factor.reindex(sessions,method="ffill")
        by_stock[ticker]=(adjusted,bar.trade_status.eq(1))
    rows=[]
    for (c,ticker),g in features.groupby(["commodity","ticker"]):
        g=g.sort_values("trade_date").reset_index(drop=True)
        valid=g.active.to_numpy(bool)&np.isfinite(g[STOCK_FIELDS].to_numpy(np.float32)).all(axis=1)
        eligible=pd.Series(valid).rolling(60,min_periods=60).sum().eq(60).to_numpy()
        dates=pd.DatetimeIndex(g.loc[eligible,"trade_date"])
        dates=dates[dates>="2021-01-01"]
        if not len(dates):
            continue
        adjusted,active=by_stock[ticker]
        m=mapping.loc[c,ticker]
        start,stop=pd.Timestamp(m.valid_from),pd.Timestamp(m.valid_to)
        anchors=sessions.get_indexer(dates)
        assert (anchors>=0).all()
        adjustment=adjusted.to_numpy(float)
        act=active.to_numpy(bool,na_value=False)
        for h in FUTURE:
            target=anchors+h
            exists=target<len(sessions)
            clipped=target.clip(max=len(sessions)-1)
            ok=exists&act[anchors]&act[clipped]&(sessions[clipped]<stop)&(dates>=start)
            a,b=adjustment[anchors],adjustment[clipped]
            ok&=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
            if ok.any():
                rows.append(pd.DataFrame({"commodity":c,"ticker":ticker,"trade_date":dates[ok],
                    "end_date":sessions[target[ok]],"horizon":h,"direction":"forward","return":b[ok]/a[ok]-1}))
            # Same realized interval [t-h, t], no use of a later price.
            past=anchors-h
            exists=past>=0
            clipped=past.clip(min=0)
            ok=exists&act[anchors]&act[clipped]&(sessions[clipped]>=start)&(dates<stop)
            a,b=adjustment[clipped],adjustment[anchors]
            ok&=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
            if ok.any():
                rows.append(pd.DataFrame({"commodity":c,"ticker":ticker,"trade_date":dates[ok],
                    "end_date":dates[ok],"horizon":h,"direction":"concurrent","return":b[ok]/a[ok]-1}))
    stock=pd.concat(rows,ignore_index=True)
    assert not stock.duplicated(["commodity","ticker","trade_date","horizon","direction"]).any()
    # Independent cross-check: the h=60 original V2 samples and labels must be identical.
    labels=pd.read_parquet(V2/"labels.parquet",columns=["commodity","ticker","trade_date","target_end_date","return_60d","split"])
    labels=labels[labels.split.isin(["train","validation"])]
    check=stock[stock.horizon.eq(60)&stock.direction.eq("forward")].copy()
    boundary=np.where(check.trade_date.dt.year.eq(2024),pd.Timestamp("2024-12-31"),pd.Timestamp("2023-12-31"))
    check=check[check.end_date<=boundary]
    joined=labels.merge(check,on=["commodity","ticker","trade_date"],how="outer",indicator=True,validate="one_to_one")
    assert joined._merge.eq("both").all(),joined._merge.value_counts()
    assert joined.target_end_date.eq(joined.end_date).all()
    np.testing.assert_allclose(joined.return_60d,joined["return"],rtol=1e-12,atol=1e-12)
    print(f"Verified {len(joined):,} original 60-session V2 labels",flush=True)
    stocks=stock.groupby(["commodity","trade_date","end_date","horizon","direction"],as_index=False).agg(
        stock_return=("return","mean"),stock_count=("ticker","nunique"))
    return stocks,len(joined)


def correlation(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    x=np.asarray(x)[valid];y=np.asarray(y)[valid]
    count=len(x)
    if count<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan,np.nan,count
    pearson=float(np.corrcoef(x,y)[0,1])
    spearman=float(pd.Series(x).rank().corr(pd.Series(y).rank()))
    return pearson,spearman,count


def tables(sessions,commodity,stocks):
    lead=[];concurrent=[];daily=[]
    for c in COMMODITIES:
        g=stocks[stocks.commodity.eq(c)].merge(commodity[c],left_on="trade_date",right_index=True,validate="many_to_one")
        g["category"]="energy" if c in ENERGY else "metal"
        daily.append(g)
        for period,(start,end) in PERIODS.items():
            period_days=sessions[(sessions>=start)&(sessions<=end)]
            for h in FUTURE:
                frame=g[g.horizon.eq(h)&g.direction.eq("forward")&g.trade_date.between(start,end)&g.end_date.le(end)].copy()
                assert frame.trade_date.is_unique
                assert (sessions.get_indexer(frame.end_date)-sessions.get_indexer(frame.trade_date)==h).all()
                # Freeze non-overlap phase to the first trading day of the interval.
                # h-spaced anchors produce disjoint future return intervals.
                nonoverlap=period_days[::h]
                sampled=frame[frame.trade_date.isin(nonoverlap)]
                for hist in HISTORY:
                    for method,sub in [("overlapping",frame),("nonoverlapping",sampled)]:
                        pearson,spearman,n=correlation(sub[f"historical_{hist}"],sub.stock_return)
                        lead.append({"Commodity":c,"Category":"energy" if c in ENERGY else "metal","Period":period,
                                     "Sampling":method,"History":hist,"Future":h,"Pearson":pearson,"Spearman":spearman,"N":n,
                                     "Calendar Anchors":len(sub),"Mean Stocks":sub.stock_count.mean()})
                same=g[g.horizon.eq(h)&g.direction.eq("concurrent")&g.trade_date.between(start,end)]
                pearson,spearman,n=correlation(same[f"concurrent_{h}"],same.stock_return)
                concurrent.append({"Commodity":c,"Category":"energy" if c in ENERGY else "metal","Period":period,
                                   "Window":h,"Pearson":pearson,"Spearman":spearman,"N":n})
    return pd.DataFrame(lead),pd.DataFrame(concurrent),pd.concat(daily,ignore_index=True)


def nonoverlap_phase_sensitivity(sessions,daily,output):
    """All fixed start offsets for 60-to-60; phases overlap with each other."""
    data=daily[(daily.direction=="forward")&(daily.horizon==60)]
    rows=[]
    for c in COMMODITIES:
        for period,(start,end) in PERIODS.items():
            dates=sessions[(sessions>=start)&(sessions<=end)]
            g=data[data.commodity.eq(c)&data.trade_date.between(start,end)&data.end_date.le(end)]
            for offset in range(60):
                sub=g[g.trade_date.isin(dates[offset::60])]
                pearson,spearman,n=correlation(sub.historical_60,sub.stock_return)
                rows.append({"Commodity":c,"Period":period,"Phase":offset,"Pearson":pearson,"Spearman":spearman,"N":n})
    frame=pd.DataFrame(rows)
    frame.to_csv(output/"nonoverlap_60_phase_sensitivity.csv",index=False)
    summary=frame.groupby(["Commodity","Period"]).agg(
        Phase_Count=("Pearson","count"),N_Min=("N","min"),N_Max=("N","max"),
        Pearson_Median=("Pearson","median"),Pearson_Min=("Pearson","min"),Pearson_Max=("Pearson","max"),
        Pearson_Negative_Phases=("Pearson",lambda x:x.lt(0).sum()),
        Spearman_Median=("Spearman","median"),Spearman_Min=("Spearman","min"),Spearman_Max=("Spearman","max"),
        Spearman_Negative_Phases=("Spearman",lambda x:x.lt(0).sum())).reset_index()
    summary.to_csv(output/"nonoverlap_60_phase_summary.csv",index=False)


def plot_heatmaps(lead,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    cmap=plt.get_cmap("RdBu_r")
    norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1)
    for c in COMMODITIES:
        fig,axes=plt.subplots(2,2,figsize=(10.7,7.8),constrained_layout=True)
        fig.suptitle(f"{c.replace('_',' ').title()} | Commodity history vs future stock returns",fontsize=15,fontweight="bold")
        for i,period in enumerate(("Train 2021-2023","Validation 2024")):
            subset=lead[(lead.Commodity==c)&(lead.Period==period)&(lead.Sampling=="overlapping")]
            for j,metric in enumerate(("Pearson","Spearman")):
                ax=axes[i,j]
                matrix=subset.pivot(index="History",columns="Future",values=metric).loc[HISTORY,FUTURE]
                image=ax.imshow(matrix,cmap=cmap,norm=norm,aspect="auto")
                for r,h in enumerate(HISTORY):
                    for k,f in enumerate(FUTURE):
                        val=matrix.loc[h,f]
                        ax.text(k,r,f"{val:.2f}" if pd.notna(val) else "NA",ha="center",va="center",
                                color="white" if abs(val)>.57 else "#263238",fontsize=10)
                ax.set_title(f"{period} | {metric}")
                ax.set_xticks(range(len(FUTURE)),FUTURE);ax.set_yticks(range(len(HISTORY)),HISTORY)
                ax.set(xlabel="Future stock return (sessions)",ylabel="Historical commodity return (sessions)")
        fig.colorbar(image,ax=axes,shrink=.85,pad=.02,label="Correlation")
        fig.savefig(output/f"{c}_lead_lag_heatmap.png",dpi=150);plt.close(fig)


def plot_copper(lead,same,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    periods=["2021","2022","2023","Validation 2024"]
    l=lead[(lead.Commodity=="copper")&(lead.History==60)&(lead.Future==60)]
    sync=same[(same.Commodity=="copper")&(same.Window==60)].set_index("Period").loc[periods]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    fig.suptitle("Copper | stability of 60-session correlations",fontsize=16,fontweight="bold")
    for ax,metric in zip(axes,("Pearson","Spearman")):
        for sampling,label,color,marker in [("overlapping","Past 60 → future 60","#386e9d","o"),
                                            ("nonoverlapping","Non-overlapping future 60","#c65a38","s")]:
            g=l[l.Sampling.eq(sampling)].set_index("Period").loc[periods]
            ax.plot(range(4),g[metric],marker=marker,lw=2,label=label,color=color)
            if sampling=="nonoverlapping":
                for x,(_,v) in enumerate(g.iterrows()):
                    ax.annotate(f"N={int(v.N)}",(x,v[metric]),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9,color=color)
        ax.plot(range(4),sync[metric],marker="^",lw=2,label="Concurrent 60",color="#27866d")
        ax.axhline(0,color="gray",lw=1);ax.set_ylim(-1.08,1.1)
        ax.set_xticks(range(4),["2021","2022","2023","2024"]);ax.set_title(metric)
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc="best")
    fig.savefig(output/"copper_annual_stability.png",dpi=170);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sessions=market_calendar()
    histories,sources=commodity_history(sessions)
    stocks,verified=stock_returns(sessions)
    lead,same,daily=tables(sessions,histories,stocks)
    assert len(lead)==8*5*6*5*2 and len(same)==8*5*5
    assert not lead.duplicated(["Commodity","Period","Sampling","History","Future"]).any()
    assert not same.duplicated(["Commodity","Period","Window"]).any()
    lead.to_csv(OUT/"lead_lag_correlations.csv",index=False)
    same.to_csv(OUT/"concurrent_correlations.csv",index=False)
    daily.to_parquet(OUT/"daily_aligned_returns.parquet",index=False)
    sources.to_csv(OUT/"commodity_sources.csv",index=False)
    annual=lead[lead.History.eq(60)&lead.Future.eq(60)&lead.Period.ne("Train 2021-2023")]
    annual.to_csv(OUT/"annual_60_to_60.csv",index=False)
    compare=lead[lead.Period.isin(["Train 2021-2023","Validation 2024"])].pivot(
        index=["Commodity","Category","Sampling","History","Future"],columns="Period",values=["Pearson","Spearman","N"])
    compare.columns=[" ".join(i) for i in compare.columns]
    compare=compare.reset_index()
    for metric in ("Pearson","Spearman"):
        a=compare[f"{metric} Train 2021-2023"];b=compare[f"{metric} Validation 2024"]
        compare[f"{metric} Sign Reversal"]=(a*b<0).where(a.notna()&b.notna())
        compare[f"{metric} Delta"]=b-a
    compare.to_csv(OUT/"train_validation_stability.csv",index=False)
    group=lead.groupby(["Category","Period","Sampling","History","Future"])[["Pearson","Spearman"]].agg(["mean","count"])
    group.columns=[" ".join(x) for x in group.columns]
    group.reset_index().to_csv(OUT/"energy_metal_equal_weight.csv",index=False)
    nonoverlap_phase_sensitivity(sessions,daily,OUT)
    plot_heatmaps(lead,OUT)
    plot_copper(lead,same,OUT)
    (OUT/"analysis_method.json").write_text(json.dumps({
        "verified_60_session_original_labels":verified,"stock_anchor_eligibility":"existing V2 60-session active stock window and finite required stock fields",
        "target_eligibility":"active endpoints, valid mapping at both endpoints, available positive adjusted close",
        "commodity_timing":"leading uses close on prior A-share session, concurrent uses same realized interval; spot price follows existing Stage2 convention",
        "nonoverlap":"fixed first market session in each statistics period, then stride forward horizon; 60-to-60 additionally displays all sixty fixed offsets, which overlap each other",
        "universe_pit":"frozen existing provisional historical mapping, not verified historical PIT",
        "statistics":"Pearson and average-rank Spearman; no iid p-values; sign reversals exclude zero/NaN",
        "test_period_used":False},indent=2))
    print(f"Saved {len(lead)} lead/lag and {len(same)} concurrent correlations to {OUT}")


if __name__=="__main__":
    main()

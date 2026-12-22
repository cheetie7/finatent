"""Six-horizon, common-sample commodity ablation with independent seed-42 models."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.commodity.fundamental_v2_dataset import PREDICTION_HORIZONS
from models.commodity.analyze_round1 import decompose, errors
from models.commodity.metrics import evaluate_predictions
from models.commodity.round1 import CONFIG, atomic_csv, atomic_text, run as run_round
from models.commodity.runner import read_config

ROOT=Path("experiments/commodity_v2/horizon_ablation_common_seed42")
HORIZONS=PREDICTION_HORIZONS
MODELS=("stock_factor","stock_factor_commodity","stock_factor_fundamental","full_model")
DISPLAY=dict(zip(MODELS,("M3","M4","M5","M6")))
PAIRS=(("M3 → M4",MODELS[0],MODELS[1]),("M5 → M6",MODELS[2],MODELS[3]))
METRICS=("MAE","MSE","RMSE","Mean RankIC","RankICIR","Industry MAE","Industry RMSE",
         "Industry Pearson","Relative MAE","Relative RMSE")
HIGHER={"Mean RankIC","RankICIR","Industry Pearson"}
KEYS=["commodity","trade_date","ticker"]


def multi_horizon_root(base):
    return Path(base.get("multi_horizon_root", Path(base["dataset_root"]).parent/"dataset_multi_horizon"))


def horizon_config(base,horizon,root):
    cfg=deepcopy(base)
    cfg["models"]={name:base["models"][name] for name in MODELS}
    cfg["experiment"]["models"]=list(MODELS)
    cfg["prediction_horizon"]=horizon
    cfg["sample_mode"]="common"
    cfg["multi_horizon_root"]=str(multi_horizon_root(base))
    cfg["output_dir"]=str(root/f"horizon_{horizon}")
    return cfg


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda:handle.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def prepare(base):
    multi_root=multi_horizon_root(base)
    all_labels=pd.read_parquet(multi_root/"labels.parquet")
    # Read only train and validation keys and targets for experimental work.
    labels=all_labels.loc[all_labels.common&all_labels.split.isin(["train","validation"])].copy()
    del all_labels
    assert set(labels.prediction_horizon)==set(HORIZONS)
    assert not labels.duplicated(KEYS+["prediction_horizon"]).any()
    columns=KEYS+["split","window_start","window_stop","fundamental_index"]
    reference=None
    for h in HORIZONS:
        subset=labels[labels.prediction_horizon.eq(h)].sort_values(KEYS)[columns].reset_index(drop=True)
        if reference is None:reference=subset
        else:pd.testing.assert_frame_equal(reference,subset)
    assert labels.groupby("prediction_horizon").split.value_counts().unstack().nunique().eq(1).all()
    labels.trade_date=labels.trade_date.map(str)
    print("Common samples per horizon:",labels[labels.prediction_horizon.eq(60)].split.value_counts().to_dict(),flush=True)
    print("Previous 60-day experiments used independent samples; no reuse.",flush=True)
    manifest=json.loads((multi_root/"manifest.json").read_text())
    assert all(sha(p)==digest for p,digest in manifest["frozen_input_sha256"].items())
    return labels


def compare_numeric(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-10,atol=1e-12,equal_nan=True)


def collect(root,base,labels):
    records=[]
    for h in HORIZONS:
        cfg=horizon_config(base,h,root)
        for commodity in cfg["commodities"]:
            expected=labels[labels.prediction_horizon.eq(h)&labels.commodity.eq(commodity)&labels.split.eq("validation")].sort_values(KEYS)
            for name in MODELS:
                d=root/f"horizon_{h}"/commodity/name
                if not (d/"completion.json").exists():
                    continue
                result=json.loads((d/"completion.json").read_text())
                assert json.loads((d/"resolved_config.json").read_text())==cfg
                log=pd.read_csv(d/"training_log.csv")
                best=log.loc[log.validation_mae.idxmin()]
                state=torch.load(d/"best_checkpoint.pt",map_location="cpu",weights_only=True)
                assert state["config"]==cfg and state["commodity"]==commodity and state["model_name"]==name
                assert state["epoch"]==result["Best Epoch"]==int(best.epoch)
                assert state["best_epoch"]==state["epoch"]
                assert np.allclose(log.learning_rate,base["training"]["learning_rate"],rtol=0,atol=1e-15)
                assert np.allclose(log.next_learning_rate,base["training"]["learning_rate"],rtol=0,atol=1e-15)
                assert len(log)==base["training"]["epochs"] or log.stale_epochs.iloc[-1]==base["training"]["patience"]
                assert not (d/"test_evaluation_metrics.json").exists()
                pred=pd.read_parquet(d/"validation_predictions.parquet").sort_values(KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(pred[KEYS],expected[KEYS].reset_index(drop=True),check_dtype=False)
                np.testing.assert_array_equal(pred.label.to_numpy(np.float32),expected.target_return.to_numpy(np.float32))
                assert np.isfinite(pred[["prediction","label"]]).all().all()
                rank=evaluate_predictions(pred,min_group_size=cfg["metrics"]["min_group_size"])
                mae,mse,rmse=errors(pred.prediction,pred.label)
                info,_,_=decompose(pred)
                compare_numeric([mae,mse,rmse,rank["mean_rank_ic"],rank["rank_ic_ir"]],
                                [result["MAE"],result["Validation Loss"],result["RMSE"],result["Mean RankIC"],result["RankICIR"]])
                compare_numeric([rank["mean_rank_ic"],rank["rank_ic_ir"]],[info["Mean RankIC"],info["RankICIR"]])
                records.append({"Horizon":h,"Commodity":commodity,"Seed":cfg["training"]["seed"],"Model":DISPLAY[name],
                                "Model Key":name,"Best Epoch":int(best.epoch),"Completed Epochs":len(log),
                                "Train Loss":float(best.train_mse),"Validation Loss":mse,
                                "MAE":mae,"MSE":mse,"RMSE":rmse,**info,
                                "Validation Samples":len(pred),"Parameters":result["Parameters"],
                                "Run Directory":str(d)})
    frame=pd.DataFrame(records)
    if len(frame):
        atomic_csv(frame,root/"all_experiments.csv")
    print(f"COLLECTED {len(frame)}/{len(HORIZONS)*len(base['commodities'])*len(MODELS)} runs",flush=True)
    return frame


def summarize(root,frame,base):
    total=len(HORIZONS)*len(base["commodities"])*len(MODELS)
    if len(frame)!=total or frame.duplicated(["Horizon","Commodity","Seed","Model"]).any():
        raise ValueError(f"Expected {total} unique completed experiments")
    stat_rows=[]
    # Seed statistics are kept separate from dispersion across commodities.
    for (h,model,c),g in frame.groupby(["Horizon","Model","Commodity"],sort=True):
        row={"Horizon":h,"Model":model,"Commodity":c,"Seeds":g.Seed.nunique()}
        for metric in METRICS:
            row[metric+" Mean"]=g[metric].mean()
            row[metric+" Seed SD"]=g[metric].std(ddof=1)
            row[metric+" Seeds"]=g[metric].count()
        stat_rows.append(row)
    per=pd.DataFrame(stat_rows)
    atomic_csv(per,root/"model_statistics_by_commodity.csv")
    overall=[]
    for (h,model),g in per.groupby(["Horizon","Model"],sort=True):
        row={"Horizon":h,"Model":model,"Commodities":len(g)}
        for metric in METRICS:
            x=g[metric+" Mean"]
            row[metric+" Mean"]=x.mean()
            row[metric+" Commodity SD"]=x.std(ddof=1)
            row[metric+" Seed SD"]=np.nan # One seed: sampling SD is undefined.
            row[metric+" Commodities"]=int(x.count())
        overall.append(row)
    atomic_csv(pd.DataFrame(overall),root/"model_statistics_equal_weight.csv")
    paired=[]
    for (h,c,seed),g in frame.groupby(["Horizon","Commodity","Seed"],sort=True):
        table=g.set_index("Model Key")
        for pair,before,after in PAIRS:
            for metric in METRICS:
                a,b=table.at[before,metric],table.at[after,metric]
                gain=(b-a) if metric in HIGHER else ((a-b)/a*100 if a!=0 else np.nan)
                paired.append({"Horizon":h,"Commodity":c,"Seed":seed,"Pair":pair,"Metric":metric,
                               "Before":a,"After":b,"Gain":gain,"Unit":"difference" if metric in HIGHER else "percent",
                               "Improved":bool(gain>1e-12) if pd.notna(gain) else None,
                               "Worsened":bool(gain< -1e-12) if pd.notna(gain) else None,
                               "Tied":bool(abs(gain)<=1e-12) if pd.notna(gain) else None})
    pairs=pd.DataFrame(paired)
    atomic_csv(pairs,root/"paired_changes_by_seed.csv")
    per_gain=pairs.groupby(["Horizon","Commodity","Pair","Metric","Unit"],sort=True).agg(
        Before=("Before","mean"),After=("After","mean"),Gain_Mean=("Gain","mean"),Gain_Seed_SD=("Gain","std"),
        Paired_Seeds=("Gain","count"),Improved_Seeds=("Improved","sum"),Worsened_Seeds=("Worsened","sum"),Tied_Seeds=("Tied","sum")).reset_index()
    atomic_csv(per_gain,root/"paired_gain_by_commodity.csv")
    gains=per_gain.groupby(["Horizon","Pair","Metric","Unit"],sort=True).agg(
        Mean_Gain=("Gain_Mean","mean"),Commodity_SD=("Gain_Mean","std"),Valid_Commodities=("Gain_Mean","count"),
        Positive_Commodities=("Gain_Mean",lambda x:(x>1e-12).sum()),
        Negative_Commodities=("Gain_Mean",lambda x:(x< -1e-12).sum()),
        Improved_Seed_Pairs=("Improved_Seeds","sum"),Paired_Seed_Count=("Paired_Seeds","sum")).reset_index()
    atomic_csv(gains,root/"paired_gain_equal_weight.csv")
    plot(root,gains,per_gain,base["commodities"])
    print(f"FINAL {total} validated runs",flush=True)


def plot(root,average,per,commodities):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    colors=["#3778a8","#25816b"]
    short=["Brent","Coking coal","Copper","SC crude","Gold","Lead","Natural gas","Zinc"]
    for metric,filename,title in [("MSE","mse_gain_line.png","MSE improvement (%)"),
                                   ("MAE","mae_gain_line.png","MAE improvement (%)"),
                                   ("Mean RankIC","rankic_change_line.png","Mean RankIC change")]:
        fig,ax=plt.subplots(figsize=(9,4.6),constrained_layout=True)
        for i,(pair,_,_) in enumerate(PAIRS):
            a=average[(average.Pair==pair)&(average.Metric==metric)].sort_values("Horizon")
            ax.plot(a.Horizon,a.Mean_Gain,marker="o",lw=2.3,label=pair,color=colors[i])
        ax.axhline(0,color="#59636b",lw=.9,ls="--")
        ax.set(xlabel="Prediction horizon (market sessions)",ylabel=title,title=f"{title} | 8 commodities, seed 42")
        ax.set_xticks(HORIZONS);ax.grid(alpha=.2);ax.legend()
        fig.savefig(root/filename,dpi=160);plt.close(fig)
    for metric,filename,title in [("MSE","mse_gain_heatmap.png","MSE improvement (%)"),
                                  ("Mean RankIC","rankic_change_heatmap.png","Mean RankIC change")]:
        fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True,constrained_layout=True)
        limit=max(abs(per.loc[per.Metric.eq(metric),"Gain_Mean"]).max(),1e-8)
        norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
        for ax,(pair,_,_) in zip(axes,PAIRS):
            values=per[(per.Pair==pair)&(per.Metric==metric)].pivot(index="Commodity",columns="Horizon",values="Gain_Mean").loc[commodities,HORIZONS]
            img=ax.imshow(values,cmap="RdYlGn",norm=norm,aspect="auto")
            for i in range(len(commodities)):
                for j in range(len(HORIZONS)):
                    value=values.iloc[i,j]
                    text=f"{value:+.1f}%" if metric=="MSE" else f"{value:+.3f}"
                    ax.text(j,i,text,ha="center",va="center",fontsize=9,color="white" if abs(value)>.70*limit else "#25323a")
            ax.set_yticks(range(len(commodities)),short);ax.set_xticks(range(len(HORIZONS)),HORIZONS)
            ax.set(xlabel="Prediction horizon",title=pair)
        fig.suptitle(f"{title} by commodity | seed 42",fontsize=15,fontweight="bold")
        fig.colorbar(img,ax=axes,shrink=.85,label=title)
        fig.savefig(root/filename,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path(CONFIG))
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--summarize-only",action="store_true")
    args=parser.parse_args()
    base=read_config(args.config)
    root=args.output_dir or (ROOT if args.config==Path(CONFIG) else Path(base["output_dir"]).parent/ROOT.name)
    root.mkdir(parents=True,exist_ok=True)
    multi_root=multi_horizon_root(base)
    assert base["training"]["device"]=="mps" and base["training"]["seed"]==42
    with (root/".run.lock").open("w") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity={"base_config":base,"horizons":list(HORIZONS),"models":list(MODELS),"seed":42,
                  "sample_mode":"common","multi_dataset_hashes":{
                      str(p):sha(p) for p in [multi_root/"manifest.json",multi_root/"labels.parquet",
                                               multi_root/"fundamental_windows.npz"]}}
        path=root/"experiment_identity.json"
        if path.exists() and json.loads(path.read_text())!=identity:
            raise ValueError("Existing horizon experiment configuration or input changed")
        atomic_text(path,json.dumps(identity,indent=2))
        labels=prepare(base)
        if not args.summarize_only:
            for h in HORIZONS:
                print(f"HORIZON {h} START",flush=True)
                run_round(horizon_config(base,h,root),root/f"horizon_{h}")
                collect(root,base,labels)
        frame=collect(root,base,labels)
        summarize(root,frame,base)


if __name__=="__main__":
    main()

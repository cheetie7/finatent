"""Daily commodity-only return prediction on the frozen Fundamental V2 train/validation splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset, MARKET_COLUMNS
from models.commodity.model import CommodityEncoder
from models.commodity.round1 import CONFIG, atomic_csv, atomic_text
from models.commodity.runner import read_config
from models.commodity.trainer import seed_everything
from models.screening.training.checkpoint import CheckpointManager

OUT=Path("experiments/commodity_v2/standalone")
MODELS=("historical_mean","commodity_linear","commodity_mlp","commodity_lstm")
DISPLAY={"historical_mean":"Historical Mean","commodity_linear":"Commodity Ridge",
         "commodity_mlp":"Commodity MLP","commodity_lstm":"Commodity LSTM"}


def daily_dataset(source, sessions):
    frame = source.samples_frame.copy()
    assert frame.split.eq(source.split).all() and frame.commodity.eq(source.commodity).all()
    assert not frame.duplicated(["ticker","trade_date"]).any()
    starts=frame.window_start.to_numpy()
    stops=frame.window_stop.to_numpy()
    assert (stops-starts==60).all()
    indexes=starts[:,None]+np.arange(60)[None,:]
    fields=source.market[indexes,:4]
    masks=source.market_mask[indexes,:4]
    assert masks.all() and np.isfinite(fields).all()
    dates=frame.trade_date
    ends=frame.target_end_date
    start,end=source.manifest["split_bounds"][source.split]
    assert dates.between(start,end).all() and ends.between(start,end).all()
    assert (sessions.get_indexer(ends)-sessions.get_indexer(dates)==60).all()
    rows=[]
    windows=[]
    for day,g in frame.groupby("trade_date",sort=True):
        assert g.target_end_date.nunique()==1
        values=fields[g.index]
        np.testing.assert_array_equal(values,np.broadcast_to(values[0],values.shape))
        # Equal weighting across actual stock samples retained by the original Dataset.
        rows.append({"commodity":source.commodity,"split":source.split,"trade_date":day,
                     "target_end_date":g.target_end_date.iloc[0],"label":g.return_60d.mean(),
                     "stocks":len(g),"tickers":"|".join(sorted(g.ticker))})
        windows.append(values[0])
    daily=pd.DataFrame(rows)
    x=np.array(windows,dtype=np.float32)
    assert x.shape==(len(daily),60,4)
    assert not daily.duplicated(["commodity","trade_date"]).any()
    return daily,x


def metrics(y,p,mean):
    y,p=np.asarray(y,float),np.asarray(p,float)
    error=p-y
    mse=float(np.mean(error**2))
    denominator=float(np.sum((y-mean)**2))
    correlation=float(np.corrcoef(y,p)[0,1]) if np.ptp(p)>0 and np.ptp(y)>0 else None
    return {"MAE":float(np.mean(abs(error))),"MSE":mse,"RMSE":float(np.sqrt(mse)),
            "Pearson":correlation,"OOS R2":1-float(np.sum(error**2))/denominator if denominator>0 else None,
            "Prediction Std":float(p.std(ddof=1))}


def ridge_fit(x,y,alpha=1.0):
    # Ridge with a fitted, unpenalized intercept; identical objective to Ridge(alpha=1).
    x=x.reshape(len(x),-1).astype(np.float64)
    y=np.asarray(y,np.float64)
    x_mean=x.mean(axis=0);y_mean=y.mean()
    centered=x-x_mean
    weights=np.linalg.solve(centered.T@centered+alpha*np.eye(x.shape[1]),centered.T@(y-y_mean))
    intercept=y_mean-x_mean@weights
    return weights, float(intercept)


class CommodityLSTM(nn.Module):
    def __init__(self,encoder_config):
        super().__init__()
        self.encoder=CommodityEncoder(**encoder_config)
        self.head=nn.Linear(self.encoder.output_size,1)

    def forward(self,x):
        return self.head(self.encoder(x))


def make_model(name,config):
    if name=="commodity_mlp":
        return nn.Sequential(nn.Flatten(),nn.Linear(240,32),nn.ReLU(),nn.Linear(32,1))
    if name=="commodity_lstm":
        return CommodityLSTM(config["encoders"]["commodity"])
    raise ValueError(name)


def train_neural(name,config,train_x,train_y,val_x,val_y,directory):
    cfg=config["training"]
    device=torch.device(cfg["device"])
    seed_everything(cfg["seed"])
    model=make_model(name,config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    loss_fn=nn.MSELoss()
    ckpt=CheckpointManager(directory)
    dataset=TensorDataset(torch.from_numpy(train_x),torch.tensor(train_y,dtype=torch.float32).reshape(-1,1))
    generator=torch.Generator().manual_seed(cfg["seed"])
    loader=DataLoader(dataset,batch_size=cfg["batch_size"],shuffle=True,generator=generator,drop_last=False)
    vx=torch.from_numpy(val_x).to(device)
    train_mean=float(np.mean(train_y))
    best_mae=float("inf");best_epoch=0;stale=0;early_best=float("inf");history=[]
    for epoch in range(1,cfg["epochs"]+1):
        epoch_seed=cfg["seed"]+epoch
        seed_everything(epoch_seed)
        generator.manual_seed(epoch_seed)
        model.train();total=0;count=0
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            p=model(x)
            assert p.shape==y.shape
            loss=loss_fn(p,y)
            assert torch.isfinite(loss)
            loss.backward()
            gradients=[p.grad for p in model.parameters()]
            assert all(g is not None for g in gradients)
            assert torch.stack([torch.isfinite(g).all() for g in gradients]).all()
            if cfg["gradient_clip_norm"] is not None:
                nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip_norm"],error_if_nonfinite=True)
            optimizer.step()
            assert torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()
            total+=float(loss.detach())*len(y);count+=len(y)
        assert count==len(train_y)
        model.eval()
        with torch.inference_mode():
            prediction=model(vx)[:,0].cpu().numpy()
        assert np.isfinite(prediction).all()
        validation=metrics(val_y,prediction,train_mean)
        mae=validation["MAE"]
        improved=mae<best_mae
        if improved:
            best_mae,best_epoch=mae,epoch
        if mae<early_best-cfg["min_delta"]:
            early_best,stale=mae,0
        else:
            stale+=1
        history.append({"epoch":epoch,"train_mse":total/count,"validation_mse":validation["MSE"],
                        "validation_mae":mae,"validation_pearson":validation["Pearson"],
                        "learning_rate":optimizer.param_groups[0]["lr"],"stale_epochs":stale})
        state={"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
               "config":config,"model_name":name,"epoch":epoch,"best_epoch":best_epoch,
               "best_validation_mae":best_mae,"history":history}
        if improved:ckpt.save("best_checkpoint.pt",state)
        ckpt.save("last_checkpoint.pt",state)
        atomic_csv(pd.DataFrame(history),directory/"training_log.csv")
        if stale>=cfg["patience"]:break
    ckpt.load("best_checkpoint.pt",model,device=device)
    model.eval()
    with torch.inference_mode():
        pred=model(vx)[:,0].cpu().numpy()
        train_pred=model(torch.from_numpy(train_x).to(device))[:,0].cpu().numpy()
    assert np.isclose(metrics(val_y,pred,train_mean)["MAE"],best_mae,rtol=1e-5,atol=1e-7)
    return pred,train_pred,best_epoch,len(history),sum(p.numel() for p in model.parameters()),pd.DataFrame(history)


def plot_curves(directory, histories, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"commodity_mlp":"#4976ad","commodity_lstm":"#25836e"}
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for name,log in histories.items():
        for ax,column in zip(axes,("train_mse","validation_mse")):
            ax.plot(log.epoch,log[column],label=DISPLAY[name],color=colors[name],lw=1.8)
    for name,losses in baseline.items():
        color="#6b7280" if name=="historical_mean" else "#b56535"
        for ax,value in zip(axes,losses):
            ax.axhline(value,color=color,ls="--",label=DISPLAY[name])
    for ax,title in zip(axes,("Train MSE","Validation MSE")):
        ax.set(title=title,xlabel="Epoch",ylabel="MSE")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(directory/"training_curves.png",dpi=150)
    plt.close(fig)


def plot_copper(out,predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.dates import MonthLocator, DateFormatter
    d=predictions[predictions.commodity.eq("copper")]
    f=d.pivot(index="trade_date",columns="model",values="prediction")
    y=d.drop_duplicates("trade_date").set_index("trade_date").label.reindex(f.index)
    colors={"historical_mean":"#777777","commodity_linear":"#b56535","commodity_mlp":"#4776ac","commodity_lstm":"#23836a"}
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True,sharey=True,constrained_layout=True)
    fig.suptitle("Copper: future 60-session average stock return (validation)",fontsize=16,fontweight="bold")
    for ax,name in zip(axes.flat,MODELS):
        ax.plot(f.index,y,label="Actual",color="#232d37",lw=1.7)
        ax.plot(f.index,f[name],label="Prediction",color=colors[name],lw=1.8)
        ax.axhline(0,color="#c3c9ce",lw=.8)
        ax.set_title(DISPLAY[name]);ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.xaxis.set_major_locator(MonthLocator(interval=2));ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        ax.grid(alpha=.2);ax.legend(loc="best",fontsize=8)
    fig.savefig(out/"copper_validation_returns.png",dpi=180)
    plt.close(fig)


def run(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    root=Path(config["dataset_root"])
    calendar=pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open,"trade_date"]).sort_values())
    assert config["training"]["seed"]==42 and config["training"]["scheduler"]["type"]=="none"
    assert config["training"]["device"]!="mps" or torch.backends.mps.is_available()
    torch.set_num_threads(2)
    identity={"config":config,"ridge_alpha":1.0,"labels":"equal weight active V2 Dataset stocks by commodity/date",
              "normalization":"frozen V2 train-only commodity scalers","dataset_manifest_sha256":hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest()}
    atomic_text(out/"experiment_config.json",json.dumps(identity,indent=2))
    summaries=[];predictions=[];samples=[];scalers=[]
    for commodity in config["commodities"]:
        directory=out/commodity;directory.mkdir(exist_ok=True)
        sources=[FundamentalV2Dataset(root=root,commodity=commodity,split=s) for s in ("train","validation")]
        (train,x),(val,v)= [daily_dataset(source,sessions) for source in sources]
        assert set(train.trade_date).isdisjoint(val.trade_date)
        train_y=train.label.to_numpy();val_y=val.label.to_numpy()
        mean=float(train_y.mean());assert np.isfinite(train_y).all() and np.isfinite(val_y).all()
        for source in sources:
            assert source.market_scaler.train_end==source.manifest["split_bounds"]["train"][1]
        scaler=sources[0].market_scaler
        for field in MARKET_COLUMNS[:4]:
            j=scaler.columns.index(field)
            scalers.append({"commodity":commodity,"field":field,"mean":scaler.mean[j],"scale":scaler.scale[j],"train_end":scaler.train_end})
        samples.extend([train,val])
        np.savez_compressed(directory/"daily_features.npz",train=x,validation=v)
        weights,intercept=ridge_fit(x,train_y)
        np.savez(directory/"ridge_parameters.npz",weights=weights,intercept=intercept,alpha=1.)
        static={
            "historical_mean":(np.full(len(val),mean),np.full(len(train),mean),1),
            "commodity_linear":(v.reshape(len(v),-1)@weights+intercept,x.reshape(len(x),-1)@weights+intercept,len(weights)+1)}
        atomic_text(directory/"historical_mean.json",json.dumps({"training_mean":mean,"training_dates":len(train)},indent=2))
        histories={};baseline={}
        for name in MODELS:
            if name in static:
                p,tp,params=static[name]
                best=epochs=None;seed=None
            else:
                p,tp,best,epochs,params,history=train_neural(name,config,x,train_y,v,val_y,directory/name)
                histories[name]=history;seed=config["training"]["seed"]
            metric=metrics(val_y,p,mean)
            train_metric=metrics(train_y,tp,mean)
            if name in static:baseline[name]=(train_metric["MSE"],metric["MSE"])
            summaries.append({"Commodity":commodity,"Model":name,"Seed":seed,"Train Dates":len(train),"Validation Dates":len(val),
                              "Best Epoch":best,"Completed Epochs":epochs,"Parameters":params,
                              "Train MSE at best checkpoint":train_metric["MSE"],**metric})
            predictions.append(val.assign(model=name,prediction=p))
            print(f"{commodity}/{name}: dates={len(train)}/{len(val)} MAE={metric['MAE']:.5f} Pearson={metric['Pearson']} R2={metric['OOS R2']:.5f}",flush=True)
        plot_curves(directory,histories,baseline)
        frame=pd.DataFrame(summaries)
        atomic_csv(frame,out/"validation_metrics.csv")
        atomic_csv(pd.concat(predictions,ignore_index=True),out/"validation_predictions.csv")
        del sources
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    metrics_frame=pd.DataFrame(summaries);prediction_frame=pd.concat(predictions,ignore_index=True)
    all_samples=pd.concat(samples,ignore_index=True)
    assert len(metrics_frame)==len(config["commodities"])*4
    assert prediction_frame.groupby(["commodity","trade_date"]).model.nunique().eq(4).all()
    assert prediction_frame.groupby(["commodity","trade_date"]).label.nunique().eq(1).all()
    assert not all_samples.duplicated(["commodity","split","trade_date"]).any()
    assert set(all_samples.split)=={"train","validation"}
    atomic_csv(all_samples,out/"daily_samples.csv")
    atomic_csv(pd.DataFrame(scalers),out/"commodity_scalers.csv")
    rows=[]
    for name,group in metrics_frame.groupby("Model",sort=False):
        row={"Model":name,"Commodities":len(group)}
        for key in ("MAE","MSE","RMSE","Pearson","OOS R2"):
            row[key]=group[key].mean();row[key+" Commodities"]=group[key].count()
        rows.append(row)
    atomic_csv(pd.DataFrame(rows),out/"equal_weight_metrics.csv")
    description=pd.DataFrame([
        ("commodity_return_1d","P[t] / P[t-1] - 1"),
        ("commodity_return_20d","P[t] / P[t-20] - 1"),
        ("commodity_return_60d","P[t] / P[t-60] - 1"),
        ("commodity_volatility_20d","rolling_std(return_1d, 20 sessions, ddof=1)")],
        columns=["field","formula"])
    description["price_basis"]="P[t] = last known price on previous A-share session; align, forward fill, then shift one session"
    feature_basis=json.loads((root/"manifest.json").read_text()).get("commodity_feature_basis")
    if feature_basis:
        description=description.rename(columns={"formula":"spot_formula"})
        description["domestic_formula"]=["same-contract close-to-close return",
            "compound prior 20 same-contract daily returns", "compound prior 60 same-contract daily returns",
            "rolling_std(same-contract daily returns, 20 sessions, ddof=1)"]
        description["price_basis"]="EIA spot: previous A-share session; domestic: " + feature_basis["domestic"]
    description["normalization"]="(x - train_mean) / train_population_std; frozen commodity-specific V2 scaler"
    atomic_csv(description,out/"input_fields.csv")
    plot_copper(out,prediction_frame)
    print(f"Completed {len(metrics_frame)} experiments; {len(all_samples)} date samples",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path(CONFIG))
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--device",default="mps")
    args=parser.parse_args()
    config=read_config(args.config)
    config["training"]["device"]=args.device
    out=args.output_dir or (OUT if args.config==Path(CONFIG) else Path(config["output_dir"]).parent/OUT.name)
    run(config,out)

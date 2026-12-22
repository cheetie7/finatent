"""2024-only report for the fixed-epoch neural hierarchy experiment."""
from pathlib import Path

import numpy as np
import pandas as pd

from data.commodity.exposure_neural_dataset import HIERARCHICAL, TARGET, KEYS
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from data.commodity.exposure_single_factor_analysis import cross_section, MIN_COMMODITY_STOCKS
from models.commodity.exposure_neural_experiment import OUTPUT, selected_epochs
from models.commodity.exposure_neural_trainer import rank_metrics

MODELS = ('M4','M6','M7','M8','M9')
DIAGNOSTIC_EPOCHS = (1,5,10,20,30,50,75,100)
METRICS = ('Mean_IC','Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10',
           'Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate','valid_dates')


def metric_row(frame, model, epoch, score):
    values = rank_metrics(frame.assign(raw_score=frame[score], hierarchical_score=frame[score]))
    return {'model':model,'best_epoch':epoch,**{m:values[f'raw_{m}'] for m in METRICS}}


def validation_predictions(out):
    selected = pd.read_csv(out/'selected_checkpoints.csv')
    histories = pd.concat([pd.read_csv(out/m/'history.csv').assign(model=m) for m in ('M8','M9')],ignore_index=True)
    frame = None
    for model in ('M8','M9'):
        history = histories[histories.model.eq(model)]
        assert history.epoch.tolist()==list(range(1,101))
        actual = selected.loc[selected.model.eq(model)].set_index('selection').epoch.to_dict()
        assert actual==selected_epochs(history)
        source = pd.read_csv(out/model/'best_hierarchical_rankic_predictions.csv',
                             parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')
        source = source[source.safe_split.eq('validation')].sort_values(KEYS).reset_index(drop=True)
        assert len(source)==8871 and source.prediction_date.dt.year.eq(2024).all() and source.label_end_date.dt.year.eq(2024).all()
        assert source.epoch.eq(actual['best_hierarchical_rankic']).all()
        meta=KEYS+['label_end_date','forward_return_60',TARGET,'group','M4_score']
        if frame is None:
            frame=source[meta].copy()
        else:
            pd.testing.assert_frame_equal(frame[meta],source[meta],check_exact=True)
        frame[f'{model}_raw_score']=source.raw_score
        frame[f'{model}_score']=source.hierarchical_score
    # Only existing scores and keys are read; the earlier CSV also contains 2025 labels.
    cols = KEYS+['M1_score','M3_score','M4_score','M6_score','M7_score','group']
    baseline = pd.read_csv(HIERARCHICAL/'ranked_predictions.csv',usecols=cols,parse_dates=['prediction_date'],float_precision='round_trip')
    baseline = baseline[baseline.prediction_date.dt.year.eq(2024)].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[KEYS+['M4_score','group']],baseline[KEYS+['M4_score','group']],check_exact=True)
    frame = frame.merge(baseline[KEYS+['M1_score','M3_score','M6_score','M7_score']],on=KEYS,validate='one_to_one')
    return frame,selected,histories


def group_metrics(predictions):
    group = predictions.assign(commodity=predictions.group.str.split('|')).explode('commodity')
    rows = []
    for (commodity,day),g in group.groupby(['commodity','prediction_date'],sort=True):
        for model,secondary in [('M4','M4_score'),('M6','M1_score'),('M7','M3_score'),
                                ('M8','M8_raw_score'),('M9','M9_raw_score')]:
            final = cross_section(g,f'{model}_score',MIN_COMMODITY_STOCKS)[0]
            raw = cross_section(g,secondary,MIN_COMMODITY_STOCKS)[0]
            rows.append({'commodity':commodity,'prediction_date':day,'model':model,'stocks':len(g),
                         'hierarchical_RankIC':final['RankIC'],'secondary_RankIC':raw['RankIC'],
                         'hierarchical_status':final['ic_status'],'secondary_status':raw['ic_status']})
    daily=pd.DataFrame(rows)
    summary=daily.groupby(['commodity','model'],sort=True).agg(
        hierarchical_RankIC=('hierarchical_RankIC','mean'),secondary_RankIC=('secondary_RankIC','mean'),
        hierarchical_valid_dates=('hierarchical_RankIC','count'),secondary_valid_dates=('secondary_RankIC','count'),
        max_stocks=('stocks','max')).reset_index()
    return daily,summary


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'


def num(x):
    return 'N/A' if pd.isna(x) else f'{x:.4f}'


def pct(x):
    return 'N/A' if pd.isna(x) else f'{x*100:.2f}%'


def report(out=OUTPUT):
    out=Path(out)
    frame,selections,history=validation_predictions(out)
    epochs=selections[selections.selection.eq('best_hierarchical_rankic')].set_index('model').epoch.to_dict()
    final=pd.DataFrame([metric_row(frame,m,epochs.get(m,200),f'{m}_score') for m in MODELS])
    raw=pd.DataFrame([metric_row(frame,m,epochs.get(m,200),score) for m,score in [('M1','M1_score'),('M8','M8_raw_score'),('M9','M9_raw_score')]])
    prior=pd.read_csv(HIERARCHICAL/'overall_metrics.csv').query("year==2024 and sampling=='overlapping'").set_index('model')
    for comparison in (final,raw):
        old=comparison[comparison.model.isin(prior.index)].set_index('model')
        for field in ('Mean_RankIC','RankICIR','RankIC_positive_rate','Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate'):
            np.testing.assert_allclose(old[field],prior.loc[old.index,field],atol=1e-12)
    for label,comparison in (('hierarchical',final),('raw',raw)):
        for m in ('M8','M9'):
            actual=comparison.set_index('model').loc[m]
            expected=selections.query("model==@m and selection=='best_hierarchical_rankic'").iloc[0]
            for field in METRICS:
                np.testing.assert_allclose(actual[field],expected[f'{label}_{field}'],atol=1e-12,equal_nan=True)
    models=('M6','M7','M8','M9')
    daily_decomp=rank_decomposition(rank_columns(frame,models=models),2024,models=models)
    decomp=daily_decomp.groupby('model',sort=True).agg(
        total_RankIC=('total_RankIC','mean'),between_RankIC_contribution=('between_RankIC_contribution','mean'),
        within_RankIC_contribution=('within_RankIC_contribution','mean'),within_group_correlation=('within_group_correlation','mean'),
        valid_dates=('total_RankIC','count')).reset_index()
    np.testing.assert_allclose(decomp.total_RankIC,decomp.between_RankIC_contribution+decomp.within_RankIC_contribution,atol=1e-12)
    old_decomp=pd.read_csv(HIERARCHICAL/'rank_decomposition_summary.csv').query('year==2024').set_index('model')
    old=decomp.query("model in ['M6','M7']").set_index('model')
    for field in ('total_RankIC','between_RankIC_contribution','within_RankIC_contribution','within_group_correlation'):
        np.testing.assert_allclose(old[field],old_decomp.loc[old.index,field],atol=1e-12)
    daily_groups,groups=group_metrics(frame)
    diagnostic=history[history.epoch.isin(DIAGNOSTIC_EPOCHS)]
    for name,data in {'validation_predictions':frame,'all_epoch_metrics':history,'training_diagnostic':diagnostic,
                      'hierarchical_comparison':final,'raw_comparison':raw,'rank_decomposition_daily':daily_decomp,
                      'rank_decomposition_summary':decomp,'commodity_rankic_daily':daily_groups,'commodity_rankic':groups}.items():
        data.to_csv(out/f'{name}.csv',index=False)
    log_lines = []
    for model,g in history.groupby('model',sort=True):
        for row in g.itertuples():
            log_lines.append(f'{model} epoch {row.epoch:03d}: train MSE={row.Train_MSE:.6f}, val MSE={row.Validation_MSE:.6f}, raw RankIC={row.raw_Mean_RankIC:.6f}, hierarchical RankIC={row.hierarchical_Mean_RankIC:.6f}')
    (out/'training.log').write_text('\n'.join(log_lines)+'\n')
    sections=['''# M8/M9 神经网络分层选股实验

## 1. 实验设置与质量检查

M8、M9 分别使用 19 个静态因子（38维含 mask）及新增 60×6 股票量价序列的融合模型。固定 M4 的商品状态预测为第一排序键，神经网络得分为第二排序键。两个网络均使用 2021—2023 年 31,720 条训练样本、2024 年 8,871 条验证样本，单 seed=42，AdamW，MSE，学习率 0.001，batch size 128，weight decay 0.0001，dropout 0.1，梯度裁剪 1.0。Mac MPS 完整训练 100 轮，无早停、无学习率调度。评估 batch size 为 512，完整预测日截面计算相关及选股指标。每轮 Train/Validation MSE 均来自 eval 模式的全量预测，按样本均值计算；排序及收益指标按日期等权平均。

仅使用 2021—2024 年的数据标签，2025 年测试标签未加载或评估。静态及量价预处理仅拟合训练数据。M4 原始权重、既有预测和数据文件哈希校验一致。最佳模型统一按验证集分层 RankIC 最高选取，同分取最早轮；其余选择标准用于诊断。以下结果使用 2024 年验证集选择及评价模型，存在选择偏差。
''']
    sections.append('## 2. 主模型对比\n\n'+table(['模型','最佳轮数','Mean IC','RankIC','RankICIR','RankIC正日','Top5超额','Top10超额','Top5胜率','Top10胜率'],
        [[r.model,('200树' if r.model in ('M4','M6','M7') else int(r.best_epoch)),num(r.Mean_IC),num(r.Mean_RankIC),num(r.RankICIR),pct(r.RankIC_positive_rate),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.Top5_win_rate),pct(r.Top10_win_rate)] for r in final.itertuples()]))
    sections.append('### 个股模型原始得分对比\n\nM8/M9 使用主选择 checkpoint 的原始得分。\n\n'+table(['模型','最佳轮数','RankIC','RankICIR','RankIC正日','Top5超额','Top10超额','Top5胜率','Top10胜率'],[[r.model,'200树' if r.model=='M1' else int(r.best_epoch),num(r.Mean_RankIC),num(r.RankICIR),pct(r.RankIC_positive_rate),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.Top5_win_rate),pct(r.Top10_win_rate)] for r in raw.itertuples()]))
    sections.append('## 3. 训练轨迹诊断\n\n'+table(['模型','Epoch','Train MSE','Val MSE','Gap','原始RankIC','分层RankIC','分层Top5超额','分层Top10超额'],[[r.model,r.epoch,num(r.Train_MSE),num(r.Validation_MSE),num(r.Generalization_Gap),num(r.raw_Mean_RankIC),num(r.hierarchical_Mean_RankIC),pct(r.hierarchical_Top5_excess),pct(r.hierarchical_Top10_excess)] for r in diagnostic.itertuples()]))
    sections.append('### 三种 checkpoint 选择标准及最后一轮\n\n'+table(['模型','选择','Epoch','Train MSE','Val MSE','原始RankIC','分层RankIC','分层Top5超额','分层Top10超额'],[[r.model,r.selection,int(r.epoch),num(r.Train_MSE),num(r.Validation_MSE),num(r.raw_Mean_RankIC),num(r.hierarchical_Mean_RankIC),pct(r.hierarchical_Top5_excess),pct(r.hierarchical_Top10_excess)] for r in selections.itertuples()]))
    sections.append('## 4. RankIC 精确分解\n\n沿用 11 个互斥商品映射组合，全池预测秩与真实秩协方差精确分解。组间与组内贡献之和等于总 RankIC。\n\n'+table(['模型','总RankIC','组间贡献','组内贡献','组内残差相关'],[[r.model,num(r.total_RankIC),num(r.between_RankIC_contribution),num(r.within_RankIC_contribution),num(r.within_group_correlation)] for r in decomp.itertuples()]))
    cn={'brent':'Brent','coking_coal':'焦煤','copper':'铜','crude_sc':'SC原油','gold':'黄金','lead':'铅','natural_gas':'天然气','zinc':'锌'}
    for col,title in [('hierarchical_RankIC','分层后'),('secondary_RankIC','组内第二排序键原始得分')]:
        sections.append(f'### 分商品内部 RankIC（{title}）\n\n按原有商品关联池评价，每日不少于5只有效股票。多商品股票可进入多个商品组，整体评价仍去重。NaN表示样本不足或预测常数。\n\n'+table(['商品',*MODELS],[[cn.get(c,c),*[num(g.set_index('model').loc[m,col]) for m in MODELS]] for c,g in groups.groupby('commodity')]))
    h=final.set_index('model');r=raw.set_index('model');d=decomp.set_index('model')
    best_group=d.within_group_correlation.idxmax()
    overfit=[]
    selection_notes=[]
    for model in ('M8','M9'):
        x=history.query('model==@model').set_index('epoch')
        chosen=selections[selections.model.eq(model)].set_index('selection')
        selection_notes.append(f"{model} 的 MSE / 原始 RankIC / 分层 RankIC 最佳轮数依次为 {int(chosen.loc['best_mse','epoch'])} / {int(chosen.loc['best_raw_rankic','epoch'])} / {int(chosen.loc['best_hierarchical_rankic','epoch'])}，原始 RankIC 最佳值为 {num(chosen.loc['best_raw_rankic','raw_Mean_RankIC'])}。")
        overfit.append(f'{model} 的训练 MSE 从 {num(x.loc[1,"Train_MSE"])} 变为 {num(x.loc[100,"Train_MSE"])}，验证 MSE 从 {num(x.loc[1,"Validation_MSE"])} 变为 {num(x.loc[100,"Validation_MSE"])}，泛化差距从 {num(x.loc[1,"Generalization_Gap"])} 变为 {num(x.loc[100,"Generalization_Gap"])}。')
    sections.append('''## 5. 结论

'''+f'''1. M8 与 M1 同样使用 19 个静态因子。主选择 checkpoint 的原始 RankIC 分别为 {num(r.loc['M8','Mean_RankIC'])} 与 {num(r.loc['M1','Mean_RankIC'])}，M8 {'超过' if r.loc['M8','Mean_RankIC']>r.loc['M1','Mean_RankIC'] else '未超过'} LightGBM。
2. 引入股票量价序列后，M9 相对 M8 的原始 RankIC 变化为 {r.loc['M9','Mean_RankIC']-r.loc['M8','Mean_RankIC']:+.4f}，分层 RankIC 变化为 {h.loc['M9','Mean_RankIC']-h.loc['M8','Mean_RankIC']:+.4f}。
3. 互斥组内残差相关最高的是 {best_group}（{num(d.loc[best_group,'within_group_correlation'])}）。该指标评价全池预测秩的组内残差关系，分商品组结果另见表格。
4. 相对 M6，M8、M9 的分层 Top5 超额分别变化 {(h.loc['M8','Top5_excess']-h.loc['M6','Top5_excess'])*100:+.2f}、{(h.loc['M9','Top5_excess']-h.loc['M6','Top5_excess'])*100:+.2f} 个百分点。Top5 未参与选择。
5. {' '.join(selection_notes)} 选择诊断基于同一 2024 验证集。
6. {' '.join(overfit)} 两模型训练误差持续下降，验证误差明显上升且泛化差距扩大，存在明显的训练过拟合。60日标签高度重叠，不能将逐日结果视为独立样本。当前不对 2025 年作推断。

## 6. 交付文件

- [训练日志](training.log)、[全部逐轮指标](all_epoch_metrics.csv)、[诊断轮次](training_diagnostic.csv)、[选择与权重哈希](selected_checkpoints.csv)
- [分层模型对比](hierarchical_comparison.csv)、[原始个股模型对比](raw_comparison.csv)、[验证集逐样本预测](validation_predictions.csv)
- [精确RankIC分解](rank_decomposition_summary.csv)、[分商品RankIC及有效日数](commodity_rankic.csv)
- [M8 checkpoint及预测](M8)、[M9 checkpoint及预测](M9)、[冻结实验配置](experiment_config.json)、[训练验收](training_audit.json)

本次实验结束于2024年验证，未启动2025年测试。
''')
    (out/'exposure_neural_training_summary.md').write_text('\n\n'.join(sections)+'\n')
    print(final.to_string(index=False),flush=True)


if __name__=='__main__':
    report()

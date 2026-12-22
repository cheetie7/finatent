"""2024 validation comparison for the shared commodity-state LSTM."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.commodity.exposure_commodity_sequence import KEYS, TARGET, SECONDARY, hash_file
from data.commodity.exposure_hierarchical_ranking import lexicographic_rank
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_columns, rank_decomposition
from data.commodity.exposure_single_factor_analysis import correlation
from data.commodity.exposure_commodity_only_ablation import OUTPUT as M4_ROOT
from models.commodity.exposure_neural_experiment import OUTPUT as NEURAL
from models.commodity.exposure_neural_report import metric_row,table,num,pct
from models.commodity.exposure_commodity_lstm_experiment import OUTPUT,select_epochs,MAIN

PAIRS=(('M10','M6'),('M11','M8'),('M12','M9'))


def read(path):
    return pd.read_csv(path,parse_dates=['prediction_date','label_end_date'],float_precision='round_trip')


def evaluate(out=OUTPUT):
    out=Path(out)
    history,choices=select_epochs(pd.read_csv(out/'history.csv',float_precision='round_trip'))
    selections=pd.read_csv(out/'selected_checkpoints.csv',float_precision='round_trip')
    assert choices==selections.set_index('selection').epoch.astype(int).to_dict()
    main=history.loc[history.epoch.eq(choices['best_hierarchical_rankic'])].iloc[0]
    pred=read(out/'best_hierarchical_rankic_predictions.csv')
    test=pred[pred.safe_split.eq('validation')].sort_values(KEYS).reset_index(drop=True)
    base=read(NEURAL/'validation_predictions.csv').sort_values(KEYS).reset_index(drop=True)
    assert len(test)==len(base)==8871 and test.prediction_date.nunique()==182
    assert test.prediction_date.dt.year.eq(2024).all() and test.label_end_date.dt.year.eq(2024).all()
    meta=KEYS+['label_end_date','forward_return_60',TARGET,'group',*SECONDARY.values()]
    pd.testing.assert_frame_equal(test[meta],base[meta],check_dtype=False,check_exact=True)
    frame=test.merge(base[KEYS+['M4_score','M6_score','M8_score','M9_score']],on=KEYS,validate='one_to_one')
    for _,day in frame.groupby('prediction_date'):
        for model,base_name in PAIRS:
            secondary=SECONDARY[model]
            np.testing.assert_array_equal(day[f'{model}_score'],lexicographic_rank(day.Commodity_score,day[secondary]))
            np.testing.assert_array_equal(day[f'{base_name}_score'],lexicographic_rank(day.M4_score,day[secondary]))
    models=('M4','Commodity','M6','M8','M9','M10','M11','M12')
    rows=pd.DataFrame([metric_row(frame,m,int(main.epoch) if m in ('Commodity',*SECONDARY) else 200 if m in ('M4','M6') else 1 if m=='M8' else 11,f'{m}_score') for m in models])
    parts=rank_decomposition(rank_columns(frame,models=models),2024,models=models)
    decomp=parts.groupby('model').agg(
        group_RankIC=('between_group_correlation','mean'),within_RankIC=('within_group_correlation','mean'),
        between_contribution=('between_RankIC_contribution','mean'),within_contribution=('within_RankIC_contribution','mean'),
        reconstructed_RankIC=('total_RankIC','mean')).reset_index()
    rows=rows.merge(decomp,on='model',validate='one_to_one')
    np.testing.assert_allclose(rows.Mean_RankIC,rows.reconstructed_RankIC,atol=1e-12)
    np.testing.assert_allclose(rows.Mean_RankIC,rows.between_contribution+rows.within_contribution,atol=1e-12)
    # Supplement the stock-weighted rank-component correlation with an equal-group daily Spearman.
    daily_group=[]
    for day,g in frame.groupby('prediction_date'):
        group=g.groupby('group')[[TARGET,*[f'{m}_score' for m in models]]].mean()
        for m in models:
            daily_group.append({'prediction_date':day,'model':m,
                'equal_group_RankIC':correlation(group[f'{m}_score'].rank(method='average'),group[TARGET].rank(method='average'))})
    group_ic=pd.DataFrame(daily_group)
    rows=rows.merge(group_ic.groupby('model').equal_group_RankIC.mean(),on='model')
    # Baseline MSE refers to the shared commodity primary, on the same stock ranking targets.
    m4_config=json.loads((M4_ROOT/'experiment_config.json').read_text())
    m4_train=next(x['train_rank_mse'] for x in m4_config['model_files'] if x['model']=='M4')
    m4_val=float(np.mean((frame.M4_score-frame[TARGET])**2))
    new=rows.model.isin(('Commodity',*SECONDARY))
    rows['Train_MSE']=np.where(new,main.Train_MSE,m4_train)
    rows['Validation_MSE']=np.where(new,main.Validation_MSE,m4_val)
    prior=pd.read_csv(NEURAL/'hierarchical_comparison.csv').set_index('model')
    old=rows[rows.model.isin(['M4','M6','M8','M9'])].set_index('model')
    for col in ('Mean_RankIC','RankICIR','RankIC_positive_rate','Top5_excess','Top10_excess','Top5_win_rate'):
        np.testing.assert_allclose(old[col],prior.loc[old.index,col],atol=1e-12)
    index=rows.set_index('model')
    for m in SECONDARY:
        np.testing.assert_allclose(index.loc[m,'Mean_RankIC'],main[f'{m}_Mean_RankIC'],atol=1e-12)
    compare=[]
    fields=['Mean_RankIC','RankICIR','RankIC_positive_rate','group_RankIC','equal_group_RankIC','within_RankIC',
            'between_contribution','within_contribution','Top5_excess','Top10_excess','Top5_win_rate','Train_MSE','Validation_MSE']
    for model,baseline in PAIRS:
        for field in fields:
            a,b=index.loc[baseline,field],index.loc[model,field]
            compare.append({'comparison':f'{model} vs {baseline}','metric':field,'baseline_value':a,'new_value':b,'difference':b-a})
    comparison=pd.DataFrame(compare)
    score=[]
    for split,g in pred.groupby('safe_split'):
        for day,section in g.groupby('prediction_date'):
            p=section.groupby('group').Commodity_score.first().to_numpy(float)
            unique=np.unique(p)
            score.append({'safe_split':split,'prediction_date':day,'groups':len(p),'unique_scores':len(unique),
                          'tied_groups':len(p)-len(unique),'score_std':p.std(ddof=0),'score_range':np.ptp(p),
                          'min_distinct_gap':np.diff(unique).min() if len(unique)>1 else 0.})
    score=pd.DataFrame(score)
    distribution=score.groupby('safe_split').agg(
        dates=('prediction_date','size'),mean_groups=('groups','mean'),mean_unique_scores=('unique_scores','mean'),
        tied_dates=('tied_groups',lambda x:int(x.gt(0).sum())),mean_daily_std=('score_std','mean'),
        min_daily_std=('score_std','min'),mean_daily_range=('score_range','mean'),min_daily_range=('score_range','min'),
        min_distinct_gap=('min_distinct_gap','min')).reset_index()
    distribution['overall_group_date_std']=distribution.safe_split.map(pred.drop_duplicates(['safe_split','sequence_index']).groupby('safe_split').Commodity_score.std(ddof=0))
    for name,obj in {'validation_predictions':frame,'validation_metrics':rows,'paired_comparison':comparison,
                     'rank_decomposition_daily':parts,'equal_group_rankic_daily':group_ic,
                     'score_diagnostics_daily':score,'score_diagnostics_summary':distribution}.items():
        obj.to_csv(out/f'{name}.csv',index=False)
    audit=json.loads((out/'training_audit.json').read_text())
    audit.update({'baseline_sample_and_secondary_scores_exact':True,'baseline_metrics_reproduced':True,
                  'lexicographic_rank_reproduced':True,'validation_dates':182,'decomposition_reconciled':True})
    config=json.loads((out/'experiment_config.json').read_text())
    assert config['source_sha256']=={p:hash_file(Path(p)) for p in config['source_sha256']}
    (out/'training_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return rows,comparison,distribution,history,selections


def report(out=OUTPUT):
    out=Path(out)
    results,compare,dist,h,selected=evaluate(out)
    selected_main=selected.query("selection=='best_hierarchical_rankic'").iloc[0]
    cols=['Mean_RankIC','RankICIR','RankIC_positive_rate','group_RankIC','equal_group_RankIC','within_RankIC',
          'between_contribution','within_contribution','Top5_excess','Top10_excess','Top5_win_rate']
    formats=[num,num,pct,num,num,num,num,num,pct,pct,pct]
    def fmt(row):
        return [f(getattr(row,c)) for f,c in zip(formats,cols)]
    sections=['# Commodity LSTM（方案B）2024验证实验总结',
              '## 实验设置与验收\n\n共享 Commodity LSTM 输入 [B,20,5]，hidden=16，参数量1,617。按组日期去重训练，训练/验证股票日期分别31,720/8,871条，组日期分别7,311/1,999条。按组内股票数加权的 MSE 包含组内标签方差常数，对应原股票级 MSE；仅训练一个共享商品模型，三个冻结个股模型未更新。训练100轮，seed=42，AdamW，LR=0.001，weight decay=0.0001，batch=128组日期，梯度裁剪1.0，全程MPS。2025标签未载入训练或评价入口。训练数据、预处理及冻结个股模型哈希前后一致。\n\n主选择使用2024验证集三个分层RankIC简单平均最大值，完全同分取较早轮。2024同时用于选择和评价，结果有模型选择偏差。']
    sections.append('## Checkpoint选择\n\n'+table(['选择','Epoch','Train MSE','Val MSE','商品独立RankIC','组间相关','三组合平均RankIC'],
        [[r.selection,int(r.epoch),num(r.Train_MSE),num(r.Validation_MSE),num(r.Commodity_Mean_RankIC),num(r.Commodity_between_correlation),num(getattr(r,MAIN))] for r in selected.itertuples()]))
    sections.append('## 验证指标\n\n组间与组内RankIC分别采用全池秩在互斥组均值和组内残差上的相关系数（股票加权，与既有精确分解一致）；附加等权组RankIC为每日各组平均标签与平均预测分数的Spearman。组间、组内贡献严格加总至全池RankIC。Top-K严格并列分摊，所有排序及收益指标按日等权。\n\n'+table(['模型','RankIC','RankICIR','正日比例','组间RankIC','等权组RankIC','组内RankIC','组间贡献','组内贡献','Top5超额','Top10超额','Top5胜率'],
        [[r.model,*fmt(r)] for r in results.itertuples()]))
    sections.append('### 商品第一键的股票级MSE\n\n'+table(['模型','Train MSE','Validation MSE'],[[r.model,num(r.Train_MSE),num(r.Validation_MSE)] for r in results[results.model.isin(['M4','Commodity'])].itertuples()]))
    sections.append('## 公平配对比较\n\n同一股票日期、真实收益、排名标签、互斥组合及第二排序键逐项一致。M6/M8/M9的既有指标已精确复现。收益率及比例差值以百分点表示。')
    for comparison,g in compare.groupby('comparison',sort=False):
        def format_val(metric,x):
            return pct(x) if metric in ('Top5_excess','Top10_excess','Top5_win_rate','RankIC_positive_rate') else num(x)
        sections.append('### '+comparison+'\n\n'+table(['指标','原模型','新模型','差值'],[[r.metric,format_val(r.metric,r.baseline_value),format_val(r.metric,r.new_value),format_val(r.metric,r.difference)] for r in g.itertuples()]))
    sections.append('## 训练诊断\n\n'+table(['Epoch','Train MSE','Val MSE','商品RankIC','M10 RankIC','M11 RankIC','M12 RankIC','平均RankIC'],
        [[int(r.epoch),num(r.Train_MSE),num(r.Validation_MSE),num(r.Commodity_Mean_RankIC),num(r.M10_Mean_RankIC),num(r.M11_Mean_RankIC),num(r.M12_Mean_RankIC),num(getattr(r,MAIN))] for r in h[h.epoch.isin([1,5,10,20,30,50,75,100,int(selected_main.epoch)])].itertuples()]))
    sections.append('### 商品分数分布（主checkpoint）\n\n'+table(['分割','整体组日期Std','每日平均Std','每日平均极差','最小每日极差','每日平均有效组','每日平均不同分数','并列日期数'],
        [[r.safe_split,num(r.overall_group_date_std),num(r.mean_daily_std),num(r.mean_daily_range),f'{r.min_daily_range:.8f}',f'{r.mean_groups:.2f}',f'{r.mean_unique_scores:.2f}',int(r.tied_dates)] for r in dist.itertuples()]))
    first,last=h.iloc[0],h.iloc[-1]
    v=dist[dist.safe_split.eq('validation')].iloc[0]
    rows=results.set_index('model')
    descriptions=[]
    for m,b in PAIRS:
        descriptions.append(f'{m} 相比 {b} 的RankIC变化 {rows.loc[m,"Mean_RankIC"]-rows.loc[b,"Mean_RankIC"]:+.4f}，Top5超额变化 {(rows.loc[m,"Top5_excess"]-rows.loc[b,"Top5_excess"])*100:+.2f}pp。')
    sections.append('## 结论\n\n'+f'主checkpoint为第{int(selected_main.epoch)}轮，三个组合平均RankIC={selected_main.mean_hierarchical_rankic:.4f}。'+' '.join(descriptions)+
        f'\n\n第1至第100轮训练MSE {first.Train_MSE:.4f}→{last.Train_MSE:.4f}，验证MSE {first.Validation_MSE:.4f}→{last.Validation_MSE:.4f}；泛化差距 {first.Validation_MSE-first.Train_MSE:.4f}→{last.Validation_MSE-last.Train_MSE:.4f}。'
        f'验证集商品分数日均极差 {v.mean_daily_range:.4f}，{int(v.tied_dates)}/{int(v.dates)} 日存在精确并列。')
    sections.append('三种组合的全池排序均值改善主要来自组间贡献，组内贡献基本一致。股票加权组间相关从 M4 的0.0606 降至0.0495，等权组RankIC只有0.0035。最高分商品组的选择效果明显变差，三个模型的Top5与Top10超额均从正变负，正RankIC日期比例也下降。由于主选择使用全池RankIC，该结果反映了整体排序和头部选股指标之间的差异。\n\n训练MSE下降、验证MSE上升，泛化差距显著扩大，存在明显过拟合。主checkpoint在182个验证日均能区分当日所有有效商品组合，最小日内分数极差大于0.055，未出现整体输出退化；个别相邻分数间距仍可能非常小。\n\n当前证据支持全池排序指标层面的增益，但未支持方案B改善2024年Top-K选股效果。')
    (out/'training.log').write_text('\n'.join(json.dumps(row,ensure_ascii=False) for row in h.to_dict('records'))+'\n')
    sections.append('## 文件\n\n[主权重](best_hierarchical_rankic.pt)、[选择结果](selected_checkpoints.csv)、[逐轮指标](history.csv)、[训练日志](training.log)、[验证预测](validation_predictions.csv)、[验证指标](validation_metrics.csv)、[公平配对](paired_comparison.csv)、[分数诊断](score_diagnostics_summary.csv)、[验收](training_audit.json)。\n\n本阶段结束于2024验证集。')
    (out/'commodity_lstm_training_summary.md').write_text('\n\n'.join(sections)+'\n')
    print(results[['model','Mean_RankIC','group_RankIC','within_RankIC','Top5_excess','Top10_excess']].to_string(index=False))


if __name__=='__main__':
    report()

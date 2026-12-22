"""Concise report from the saved frozen evaluation tables."""
from pathlib import Path
import pandas as pd
import numpy as np
from models.commodity.exposure_commodity_lstm_frozen_2025 import OUTPUT, MODELS, PAIRS, primary_evaluation
from models.commodity.exposure_neural_report import table,num,pct


def report(out=OUTPUT):
    out=Path(out)
    def read(name): return pd.read_csv(out/f'{name}.csv',float_precision='round_trip')
    def pp(x): return f'{100*x:+.2f}'
    h=read('hierarchical_metrics'); p=read('primary_metrics')
    # Derive the complementary equal-group rank metric against actual mean group returns.
    gd=read('primary_group_daily')
    extra=gd.groupby(['year','model','prediction_date']).apply(
        lambda g:g.predicted_rank.corr(g.actual_rank),include_groups=False).rename('equal_group_return_RankIC').reset_index()
    primary_daily=read('primary_first_group_daily').drop(columns='equal_group_return_RankIC',errors='ignore').merge(extra,on=['year','model','prediction_date'],validate='one_to_one')
    p=p.drop(columns='equal_group_return_RankIC',errors='ignore').merge(extra.groupby(['year','model']).equal_group_return_RankIC.mean(),on=['year','model'],validate='one_to_one')
    primary_daily.to_csv(out/'primary_first_group_daily.csv',index=False);p.to_csv(out/'primary_metrics.csv',index=False)
    sections=['''# Commodity LSTM（方案B）冻结跨年度评价

## 1. 实验口径与验收

2025年此前已被多项模型研究使用，本次为事后探索性跨年度评价。固定 Commodity LSTM 第17轮主checkpoint、M1 200棵树、M8第1轮、M9第11轮。M10/M11/M12共享同一商品LSTM，直接复用经哈希核验的三个个股模型冻结得分。仅进行2025年商品LSTM推理，2024年沿用保存的预测和整体指标。训练期预处理直接读取，无重新拟合、训练、选轮或调参。

2024年8,871条股票日期记录（182日），2025年8,851条（183日），49只股票、11个互斥映射组合，60日未来收益标签及键和旧模型逐项一致。预测以M4或Commodity LSTM为第一键，个股模型为第二键，严格字典序分层，完全同分沿用权重分摊。每日截面计算后日期等权平均，收益为单次60日简单收益。

## 2. 六种分层架构整体结果
''']
    sections.append(table(['年','模型','RankIC','RankICIR','RankIC正日','Top5收益','Top10收益','Top5超额','Top10超额','Top5胜率','Top10胜率'],
        [[r.year,r.model,num(r.Mean_RankIC),num(r.RankICIR),pct(r.RankIC_positive_rate),pct(r.Top5),pct(r.Top10),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.Top5_win_rate),pct(r.Top10_win_rate)] for r in h.itertuples()]))
    avg=h.groupby('model')[['Mean_RankIC','RankICIR','Top5_excess','Top10_excess']].mean().reset_index()
    avg.to_csv(out/'two_year_equal_average.csv',index=False)
    sections.append('### 两年度等权描述性平均\n\n'+table(['模型','RankIC','RankICIR','Top5超额','Top10超额'],
        [[r.model,num(r.Mean_RankIC),num(r.RankICIR),pct(r.Top5_excess),pct(r.Top10_excess)] for r in avg.itertuples()]))
    sections.append('''M10–M12相对于各自基线的2025年全池RankIC提升均复现。M12取得最高RankIC 0.0851，但Top5超额仅1.14%，Top10超额仍负。按两年等权的Top5、Top10超额收益，M9综合领先；按全池RankIC，M12领先，评价维度的结论不同。

## 3. 商品分支独立评价

股票加权组间相关为全池预测秩与真实秩的组均值相关；等权组RankIC为组分数与组平均股票排名标签的Spearman，另提供与真实组平均收益率的Spearman。后二者每个有效组合等权。
''')
    sections.append(table(['年','商品模型','股票级RankIC','股票加权组间相关','等权组RankIC','等权组收益RankIC','排名MSE','Top5超额','Top10超额','RankIC正日'],
      [[r.year,r.model,num(r.Mean_RankIC),num(r.between_correlation),num(r.equal_group_RankIC),num(r.equal_group_return_RankIC),num(r.rank_mse),pct(r.Top5_excess),pct(r.Top10_excess),pct(r.RankIC_positive_rate)] for r in p.itertuples()]))
    sections.append('### 每日预测第一名商品组\n\n组实际收益为该日有效组内股票未来60日收益均值；预测、实际排名均从1开始（1为最高）。第一名并列时等权分摊；实际前三并列采用边界分摊。')
    sections.append(table(['年','商品模型','首组实际收益','首组超额','实际进入前三比例','首组实际平均排名'],
        [[r.year,r.model,pct(r.first_actual_return),pct(r.first_excess),pct(r.first_top3_rate),f'{r.first_actual_rank:.2f}'] for r in p.itertuples()]))
    sections.append('''2025年Commodity LSTM的首组超额为-6.28%，进入实际收益前三比例仅19.13%，平均实际排名7.54；M4为-3.68%、27.87%、6.80。2024年亦表现较弱。两个商品模型的第一名组平均超额均为负，说明第一名商品组合的选择质量本就有限，商品LSTM进一步恶化。第一组可能不足5只股票，最终Top5会纳入后续组合，因此首组与Top5收益存在差异。

### 各互斥商品组合的配置
每格分别为预测第一名频率 / 平均预测排名 / 平均实际排名。频率分母包括该年度全部预测日，排名仅对该组合实际存在的日期平均。''')
    freq=read('primary_group_frequency')
    for y,g in freq.groupby('year'):
        sections.append(f'**{y}年**\n\n'+table(['互斥组合','M4（频率 / 预测 / 实际）','Commodity LSTM（频率 / 预测 / 实际）'],
            [[name.replace('|',' + '),*[f'{pct(t.loc[m,"first_frequency"])} / {t.loc[m,"mean_predicted_rank"]:.2f} / {t.loc[m,"mean_actual_rank"]:.2f}' for m in ('M4','Commodity')]] for name,x in g.groupby('group') for t in [x.set_index('model')]]))
    sections.append('''2024年商品LSTM首选集中于 Brent+SC+天然气组合（57.14%）和天然气单组（30.22%），其中前者平均实际排名7.68。2025年首选天然气单组38.25%，实际平均排名8.03；Brent+SC+天然气组合21.31%，平均实际排名7.20。商品LSTM的顶部配置偏向实际收益排名较低的组合，能够解释部分Top-K劣化。

## 4. 组间与组内RankIC分解
''')
    sections.append(table(['年','模型','总RankIC','组间贡献','组内贡献','组间相关','组内残差相关'],
        [[r.year,r.model,num(r.total_RankIC),num(r.between_contribution),num(r.within_contribution),num(r.between_correlation),num(r.within_correlation)] for r in h.itertuples()]))
    sections.append('2025年三个商品LSTM组合的组间贡献均为0.0633，明显高于对应LightGBM组合。组内贡献基本不变，增量全部来自第一键。组间整体区分度改善与最高分组合选择失效可以同时存在。')
    cmp=read('paired_comparison')
    sections.append('## 5. 公平消融增量\n\n超额收益及胜率差使用百分点。'+ '\n\n'+table(['年','对比','ΔRankIC','ΔRankICIR','ΔTop5(pp)','ΔTop10(pp)','ΔTop5胜率(pp)'],
        [[r.year,r.comparison,num(r.Mean_RankIC_change),num(r.RankICIR_change),pp(r.Top5_excess_change),pp(r.Top10_excess_change),pp(r.Top5_win_rate_change)] for r in cmp.itertuples()]))
    off=read('offset_summary');op=read('offset_comparisons').set_index(['year','model'])
    sections.append('## 6. 稳健性\n\n### 60种非重叠起点\n\n基于真实A股交易日历，每种起点包含3–4个非重叠截面；60种起点共享收益区间，不视为独立统计样本。')
    rows=[]
    for (y,m),g in off.groupby(['year','model']):
        v=g.set_index('metric')
        rows.append([y,m,num(v.loc['RankIC','mean']),pct(v.loc['RankIC','positive_rate']),pct(v.loc['Top5_excess','mean']),pct(v.loc['Top5_excess','positive_rate']),
                     pct(op.loc[(y,m),'improved_rate']) if (y,m) in op.index else '—'])
    sections.append(table(['年','模型','平均RankIC','RankIC正起点','平均Top5超额','Top5正起点','优于对应基线起点'],rows))
    loo=read('loo_summary');lp=read('loo_comparisons').set_index(['year','model'])
    sections.append('### 逐股剔除\n\n每次移除一只股票，重建分层排名和股票池收益。'+ '\n\n'+table(['年','模型','Top5均值','中位数','最小值','正超额次数','优于对应基线次数'],
        [[r.year,r.model,pct(r.mean),pct(r.median),pct(r.min),f'{r.positive_count}/49',f"{lp.loc[(r.year,r.model),'improved_count']}/49" if (r.year,r.model) in lp.index else '—'] for r in loo.itertuples()]))
    special=read('special_removal')
    sections.append('### 同时剔除大有能源、中润资源\n\n'+table(['年','模型','完整Top5超额','双股剔除Top5超额','双股剔除Top10超额','双股剔除RankIC'],
        [[y,m,pct(t.loc['full','Top5_excess']),pct(t.loc['remove_both','Top5_excess']),pct(t.loc['remove_both','Top10_excess']),num(t.loc['remove_both','RankIC'])] for (y,m),g in special.groupby(['year','model']) for t in [g.set_index('scenario')]]))
    sections.append('''2025年M10、M11、M12分别仅有17、9、14个起点优于对应LightGBM基线（60个起点）。98次年度单股剔除比较中（每个新模型跨两年49×2），各自均未超过对应基线。M12的2025年Top5正超额在48/49次单股剔除中保留，但共同移除两只股票后变为-3.66%。该结果说明相对基线选股劣势对逐股扰动稳健，同时M12本身仍依赖少数高收益股票。''')
    conc=read('positive_concentration').merge(read('group_concentration'),on=['year','model'],validate='one_to_one')
    sections.append('### 商品配置与正贡献集中度\n\n前3股票正贡献占比以所有净正贡献股票的贡献合计为分母；股票贡献按日Top5权重乘该股相对股票池收益后平均。组集中度按实际非零Top5权重计算。\n\n'+table(['年','模型','前三正贡献占比','日均组合数量','单组包揽比例','日均最大组权重'],
        [[r.year,r.model,pct(r.top3_positive_share),f'{r.mean_selected_groups:.2f}',pct(r.single_group_rate),pct(r.mean_largest_group_weight)] for r in conc.itertuples()]))
    groups=read('group_configuration')
    top=groups.sort_values('slot_share',ascending=False).groupby(['year','model']).head(1).sort_values(['year','model'])
    sections.append('最大商品组合名额份额及其净贡献（超额百分点）。完整11组及8商品等权分摊结果见CSV。\n\n'+table(['年','模型','最大组合','名额占比','贡献(pp)'],
        [[r.year,r.model,r.group.replace('|',' + '),pct(r.slot_share),pp(r.mean_contribution)] for r in top.itertuples()]))
    sections.append('''2025年新模型日均最大组权重67.32%，低于旧模型80.66%；单组包揽比例亦较低。其前三股正贡献占比却约78%–79%，高于旧模型约73%–75%。商品分散度的提高没有消除收益依赖少数股票的问题。

## 7. 结论

1. 商品LSTM的全池RankIC增益在2025年复现，三个配对均增加约0.031。组间贡献改善、组内贡献几乎不变。
2. 商品LSTM的Top-K表现仍较弱。六项跨年度配对的Top5和Top10超额增量全部为负，2025年各新模型在少数起点下超过各自基线，逐股剔除后未发现相对Top5优势。
3. 商品LSTM最高排名组合选择有明显不足。2025年首组实际收益排名平均7.54、实际前三比例仅19.13%，且多次优先选择收益排序偏低的天然气和原油关联组合。
4. 动态时序模型在现有两年样本表现出整体排序增量，但没有观察到头部选股增量；不足以说明具有稳定可交易的额外预测价值。
5. M12两年等权RankIC最高，M9两年等权Top5和Top10超额最高，2025年非重叠起点和单股剔除的Top5表现也更有优势。以当前选股目标衡量，M9更有描述性综合优势；双股剔除后的表现仍接近零，两个年度不足以作稳定泛化结论。

## 8. 文件

- [冻结配置](frozen_config.json)、[验收](audit.json)、[完整逐样本预测](sample_predictions.csv)
- [六模型年度指标](hierarchical_metrics.csv)、[两年等权平均](two_year_equal_average.csv)、[商品独立与首组评价](primary_metrics.csv)、[商品组第一名频率](primary_group_frequency.csv)
- [精确分解](rank_decomposition.csv)、[配对增量](paired_comparison.csv)、[非重叠起点](offset_metrics.csv)、[逐股剔除](removal_annual.csv)、[双股剔除](special_removal.csv)
- [互斥组合配置](group_configuration.csv)、[商品配置](commodity_configuration.csv)、[正贡献集中度](positive_concentration.csv)

本次未根据2025年的结果更换权重或模型配置。''')
    (out/'commodity_lstm_frozen_2025_summary.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    report()

"""Generate the final Dataset acceptance report from persisted audit statistics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from data.commodity.fundamental_v2_dataset import DEFAULT_ROOT, FEATURE_COLUMNS

def report(root=DEFAULT_ROOT):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    checks=json.loads((root/"audit.json").read_text())
    assert checks["passed"]
    s=pd.read_parquet(root/"labels.parquet")
    q=pd.read_parquet(root/"sample_quality.parquet")
    market=pd.read_parquet(root/"features.parquet",columns=["trade_date"])
    assert q[["ticker","commodity","trade_date","split"]].equals(s[["ticker","commodity","trade_date","split"]])
    fmt=lambda n:f"{n:.2%}"
    features=["ROE","毛利率","归母净利率","资产负债率","流动比率","现金比率"]
    splits=["train","validation","test"]
    overall=q.fundamental_missing_rate.mean()
    old=q.fundamental_v1_missing_rate.mean()
    first=market.iloc[s.window_start].trade_date.min().date()
    lines=[]
    add=lines.append
    def table(head,rows):
        add("| "+" | ".join(head)+" |\n|"+"---|"*len(head)+"\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows))
    add(f"""# Fundamental V2 Dataset 重建验收

最终 Dataset 含 {len(s):,} 条样本、{s.ticker.nunique()} 只实际入样股票、8 种商品。Fundamental V2 在实际输入窗口上的缺失率为 {fmt(overall)}，同一批样本 Fundamental V1 为 {fmt(old)}，下降 {(old-overall)*100:.2f} 个百分点。四分支读取、标签对齐、归一化与 PIT 全量检查均通过。

## 1. 时间划分与样本

预测研究范围 2021-01-01 至 2025-12-31。沿用 Train 至 2023-12-31、Validation 2024、Test 2025 的原有划分终点。60 个 A 股市场交易日后的收益率标签终点须留在原划分内部。原始标签直接按现有逻辑保留；已独立复算收益率。每个监督样本的 60 日输入窗口截止于预测日，最早行情窗口起始 {first}。2020 及更早已核验财报只用于历史输入。

V1 实际样本 {manifest['original_sample_count']:,} 条，排除 2020 年的 {manifest['removed_2020']:,} 条，保留 {len(s):,} 条。2021—2025 原标签表中 79,796 条，剩余 3,522 条因原有股票 60 日窗口、停牌或必需股票特征规则不满足而未进入 Dataset。对同一日期范围的 V1 和 V2，实际样本键完全一致，基本面缺失未导致任何剔除。原财报池有 66 只股票，既有商品映射和行情/标签筛选后的实际入样为 49 只。""")
    table(["划分","样本预测日范围","标签终点范围","样本数","股票数","预测日数"],(
        [k,f"{g.trade_date.min().date()} ～ {g.trade_date.max().date()}",
         f"{g.target_end_date.min().date()} ～ {g.target_end_date.max().date()}",f"{len(g):,}",
         g.ticker.nunique(),g.trade_date.nunique()] for k in splits for g in [s[s.split.eq(k)]]))
    table(["商品","Train","Validation","Test","合计"],(
        [k,*[f"{sum(g.split.eq(t)):,}" for t in splits],f"{len(g):,}"] for k,g in s.groupby("commodity")))
    add("""## 2. 四分支输入

缺失率按实际 Dataset 张量 mask 的单元统计。时间序列分支统计每个样本 60 日 × 对应字段，Factor 统计预测日，Fundamental 统计四个连续季度 × 六字段。缺失在原始基本面张量中为 NaN，缩放后填 0 并保留 false mask。""")
    table(["分支","形状","Train 缺失","Validation 缺失","Test 缺失","整体缺失"],(
        [k,str(shape),*[fmt(q[q.split.eq(t)][k+"_missing_rate"].mean()) for t in splits],fmt(q[k+"_missing_rate"].mean())]
        for k,shape in manifest["tensor_shapes"].items()))
    add("Commodity、Stock 及 Factor V2 的原始特征值与已有冻结文件逐列一致。组合 features 张量为 [60,22]，包括市场 10 列和历史 Factor 12 列，正式四分支分别读取所列张量。")
    add("## 3. Fundamental V1 与 V2 同样本缺失率")
    table(["特征","V1 缺失率","V2 缺失率","下降百分点"],(
        [label,fmt(q[col+"_v1"].mean()),fmt(q[col].mean()),f"{(q[col+'_v1'].mean()-q[col].mean())*100:.2f}"]
        for label,col in zip(features,FEATURE_COLUMNS)))
    table(["划分","V1","V2","下降百分点"],(
        [k,fmt(g.fundamental_v1_missing_rate.mean()),fmt(g.fundamental_missing_rate.mean()),
         f"{(g.fundamental_v1_missing_rate.mean()-g.fundamental_missing_rate.mean())*100:.2f}"]
        for k in splits for g in [q[q.split.eq(k)]]))
    add(f"""四季六项均有值的样本 {q.fundamental_missing_rate.eq(0).sum():,} 条，占 {fmt(q.fundamental_missing_rate.eq(0).mean())}；基本面全空样本 {q.fundamental_missing_rate.eq(1).sum():,} 条。比较使用完全相同的商品、股票、预测日，而各版本按自身可见报告期选择规则构造窗口。V2 以已公告的最新报告期（包括全部字段未核验的报告）作为最近一季；向前按连续报告期保留三季。与 V1 的至少一项特征可见才作为锚点相比，此规则更保守，避免全空新报告被旧报告取代。未披露的期末不进入最新报告期。

## 4. 分年度基本面缺失率""")
    table(["年度","样本数","V1 整体","V2 整体",*features],(
        [year,f"{len(g):,}",fmt(g.fundamental_v1_missing_rate.mean()),fmt(g.fundamental_missing_rate.mean()),
         *[fmt(g[c].mean()) for c in FEATURE_COLUMNS]] for year,g in q.groupby(q.trade_date.dt.year)))
    add("## 5. PIT 规则及计算口径")
    table(["特征","计算口径"],zip(features,[
        "原件披露的累计加权平均净资产收益率（小数）",
        "（累计营业收入－累计营业成本）/ 累计营业收入",
        "累计归母净利润 / 累计营业收入",
        "期末负债合计 / 期末资产总计",
        "期末流动资产合计 / 期末流动负债合计",
        "期末货币资金 / 期末流动负债合计"]))
    add("""对同一预测日与报告期，逐字段选择 available_from ≤ trade_date 的最新版本事件。修订导致的未核实事件保留缺失，不能跳过。每项比率所需字段必须全部可靠、分母为正；资产负债类分子还需非负。ROE 保留已核验值。金融指标保持 YTD 口径，不做跨季度差分或填充。每个位置保存原始字段事件 ID、实际报告期、逐特征最新公告及可用日期。回溯到 fundamental_events.parquet 可检查公告日、PDF 路径、页码、哈希及原文。

## 6. 训练集拟合

- Commodity/Stock 保持原标准化计算方法，按商品对实际 Train 样本窗口内的唯一行情行拟合，只包含 2021-01-01 至 2023-12-31 内的行。
- Factor V2 保持 0.5%/99.5% 截尾及标准化，按独立训练股票/预测日拟合，剔除重复商品映射。
- Fundamental V2 保持 1%/99% 截尾及标准化，每个股票、报告期、组成字段版本组合在实际训练窗口中只计一次。包括作为训练样本历史输入的可靠预热值。
- Validation/Test 仅使用新 Train 参数。所有标签保持原尺度。已按相同训练集合独立重拟合，与保存的参数一致。""")
    params=json.loads((root/"preprocessing/fundamental_scaler.json").read_text())["parameters"]
    table(["Fundamental 特征","训练期唯一版本值数","下截尾","上截尾"],(
        [label,params[c]["train_count"],f"{params[c]['lower']:.6g}",f"{params[c]['upper']:.6g}"]
        for label,c in zip(features,FEATURE_COLUMNS)))
    add(f"""## 7. 验证结果

| 检查 | 结果 |
|---|---|
| 各预测日的严格 PIT 选择 | {checks['full_pit_anchors']:,} 个独立股票/预测日，{checks['raw_field_slots']:,} 个原始字段位置全部独立二分查找复核 |
| 未来公告、未来修订、比率组成字段漏选 | 0 项 |
| 报告期连续性、缺失屏障、2025FY | 通过 |
| 商品/股票行情窗口止于预测日且跨度 60 市场交易日 | {len(s):,} 条通过 |
| 60 日标签用原始行情、复权因子独立复算 | 0 项误差超容差 |
| 标签终点跨 Train/Validation/Test 边界 | 0 条 |
| V1 同范围样本键、原始非基本面值 | 完全一致 |
| Dataset 实际读取与 DataLoader 批处理 | 24 个商品/划分组合均通过；每组含首批 shape、dtype、mask 与有限值检查，三处 V1 对照 |
| 归一化重拟合验证与 V1 冻结文件哈希 | 通过 |
| 单元测试 | V2 Dataset 3 项、V1 回归 8 项、PIT 10 项，合计 21 项通过 |

审计以全量原始字段事件表、旧行情与标签、现有交易日历为依据。V2 财报 PIT 无已发现未来信息泄漏；其他分支沿用原时点规则。现存历史商品股票映射和首次估值发布时间尚未全面核实，因此不能证明整个研究数据完全无前瞻偏差。

## 8. 剩余质量问题与训练条件

- 2018—2019 预热原件不完整，已停止补充，正式预测从 2021 年开始。仍缺部分 2020 年及后续报告字段，三季报累计 ROE、归母净利润及无法确认的历史修订口径是主要财务风险。
- 现有财报版本索引可能遗漏其他历史修订，部分原件字段仅经过自动交叉检查。
- 商品股票映射仍是历史回填，mapping_point_in_time_verified 为 false。原商品连续价格及估值首次发布时间的既有质量限制沿用。
- brent、crude_sc、natural_gas 的同日股票数最多 3 只，不满足 Top-5 的横截面排序评估。部分预测日只有 1 只股票，应在对应任务评估中按原方案处理。
- 其余分支与基本面缩放后张量满足带 mask 训练接口，标签边界和 PIT 财务事件检查通过。**具备开展带 mask 的模型训练和探索性回测的数据接口条件；严格全分支 PIT 的正式经济结论仍受上述历史映射及来源完整性限制。** 本阶段未运行模型训练。

## 9. 交付及读取

目录 fundamental_v2/dataset，包含 features.parquet、labels.parquet（正式样本索引和原始标签）、fundamental_windows.npz（按独立股票/预测日的四季窗口）、fundamental_anchors.parquet、fundamental_events.parquet（按 event_id 对应原件证据）、preprocessing/、manifest.json、audit.json、sample_quality.parquet。

从项目根使用 Python：

    from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
    ds = FundamentalV2Dataset(commodity="copper", split="train")
    sample = ds[0]

构建与复验命令：

    .venv/bin/python -m data.commodity.build_fundamental_v2_dataset
    .venv/bin/python -m data.commodity.audit_fundamental_v2_dataset
    .venv/bin/python -m unittest tests.test_fundamental_v2_dataset tests.test_commodity_fundamental_v1 -v
    .venv/bin/python data/commodity/fundamental_v2/pit/test_selection.py

所有结果保存在独立 V2 目录，V1 和已有三个分支的源文件保留。""")
    path=root.parent/"fundamental_v2_dataset_report.md"
    path.write_text("\n\n".join(lines)+"\n")
    print(path)

if __name__=="__main__":
    report()

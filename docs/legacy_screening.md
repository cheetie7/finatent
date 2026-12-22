# finatent

finatent 实现 A 股公司研究 Agent，以及行业内股票排序研究的数据、模型与训练管线。

公司研究以公司名称或股票代码为输入，通过 LangGraph 顺序执行分析上下文初始化、公司资料查询、行业分析、公司基本面分析、三情景估值和投资建议生成，输出 Markdown 报告。数据来源使用 AKShare，结构化研究结论由 DeepSeek 生成。

股票排序研究使用 BaoStock、AKShare、申万宏源和中证指数等来源，构建历史数据、39维特征、未来20日行业超额收益标签和60日时序窗口，训练四个 PyTorch 模型。

## 环境安装

本地已验证 Python 3.13。需要能访问公开数据服务的网络环境。PyTorch 支持 CPU、CUDA 和 Apple GPU MPS，正式实验默认使用 MPS。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

依赖范围记录在 `requirements.txt`，当前尚未提供锁定版本的环境文件。

## 公司研究 Agent

将 `.env.example` 复制为 `.env`，填入自己的 `DEEPSEEK_API_KEY`，再运行：

```bash
python main.py 贵州茅台
python main.py 600519.SH
```

可通过 `DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 调整模型及接口地址。报告生成在 `reports/`。估值采用未来一年悲观、基准、乐观三种情景，由模型给出增长、净利率和目标PE假设，Python计算EPS、目标价和涨跌空间。

## 目录结构

| 目录 | 内容 |
|---|---|
| `workflows/company_research/` | 公司研究节点、状态和工作流编排 |
| `tools/` | 公司资料、财务、行业行情和估值工具 |
| `schemas/` | Pydantic 研究数据结构 |
| `app/cli/` | 公司研究报告导出 |
| `data/historical/` | 历史取数、Provider接口、原始Parquet缓存与标准化 |
| `data/pipeline/` | 补数、个股/行业/市场特征、标签与切分 |
| `data/reference/` | 带来源说明的试点行业映射与单位配置 |
| `models/screening/` | Dataset、DataLoader、四个模型及smoke test |
| `models/screening/training/` | Registry、Trainer、评估、对齐、checkpoint与实验汇总 |
| `config/` | 数据、模型、训练和正式实验配置 |
| `scripts/` | 四模型顺序训练脚本 |
| `tests/` | 数据、特征、模型及训练框架回归测试 |

`agents/`、`harness/`、`workflows/industry_selection/` 等目录中部分文件仍为预留骨架。

## 历史数据与试点范围

固定股票池采用2020年首个交易日的沪深300与中证500历史成分并集，筛选截至2025年末持续上市的股票，合计772只。当前下载行情和构建模型特征的试点为银行、电子、食品饮料各8只，共24只。行业基本面聚合额外读取相关历史成分的财务数据。

正式观察区间为2020–2025年，2019年用于预热。训练、验证、测试划分分别为2020–2023、2024和2025年。财务按公告及供应商更新时点对齐，历史行业归属保留生效区间，缺失数据保留空值。

原始缓存、标准化数据、处理产物、报告和训练checkpoint位于本地生成目录。新克隆仓库需要先准备数据。申万官方XLS和归档工作簿的下载链接、字段约定及采集顺序见[数据管线说明](../data/README.md)及[历史采集说明](../data/historical/README.md)。

准备本地证据目录后，将仓库中的试点映射复制进去：

```bash
mkdir -p data/cache
cp data/reference/*.csv data/cache/
```

按数据说明准备 `StockClassifyUse_stock.xls`、`SwClassCode_2021.xls` 和 `SwClass_2021_July.xlsx` 后运行：

```bash
python -m data.historical --warmup --audit-open \
  --sw-events data/cache/StockClassifyUse_stock.xls \
  --sw-mapping data/cache/sw_pilot_mapping.csv \
  --sw-2021-snapshot data/cache/SwClass_2021_July.xlsx \
  --sw-units data/cache/sw_pilot_units.csv
python -m data.pipeline.supplement
python -m data.pipeline.supplement_industry
python -m data.pipeline.build_features
python -m data.pipeline.validate_features
```

采集质量报告可能返回未通过验收的缺口，需查看 `quality.json`。成功分片支持缓存续跑，数据源网络错误按策略重试。完整股票池尚未全部生成阶段2模型产物。

## 模型输入与标签

| 输入 | 单样本维度 | 内容 |
|---|---|---|
| `stock_sequence` | `[60,8]` | 股票收益、价幅、量变、换手、成交额、PE、PB和市值 |
| `quant_factors` | `[20]` | 动量、风险、流动性、估值、质量、成长和规模 |
| `industry_features` | `[8]` | 行业收益、估值、增长、毛利率和ROE |
| `market_features` | `[3]` | 中证800收益、波动及试点股票等权换手率代理 |

Label 为统一交易日历上未来20个交易日股票复权收益减去起点所属行业的指数收益。跨切分边界的目标被排除。缩尾和标准化参数仅用训练期拟合，保存在 `feature_manifest.json`，Dataset直接复用。

Dataset跳过不完整窗口、停牌窗口和非有限输入。当前有效样本为训练5,596、验证2,809、测试3,338条。银行因ROIC、毛利率等缺失被排除，最终模型样本来自电子和食品饮料。验证集电子实际保留7只股票，其他切分为8只。有效训练锚点从2022年5月开始。

四个模型为 `factor_mlp`、`stock_lstm`、`lstm_factors`、`industry_aware`，共享相同Dataset和样本ID集合。模型架构及加载方式见[模型数据说明](../models/screening/README.md)。

## 测试与训练

完整测试中部分测试会读取本地生成的Parquet文件，需要先准备处理产物。

```bash
python -m unittest discover -s tests -v
python -m models.screening.smoke_factor_mlp
python -m models.screening.smoke_stock_lstm
python -m models.screening.smoke_lstm_factor
python -m models.screening.smoke_industry_aware_lstm
```

正式训练默认使用AdamW、HuberLoss、batch size 64、学习率1e-3、最多100轮、patience 10、seed 42。训练设备配置位于 `config/experiment_formal.yaml`，可改为 `cpu`、`cuda` 或 `mps`。

```bash
python -m models.screening.training.runner --config config/experiment_formal.yaml --model stock_lstm
./scripts/train_four_models.sh
```

每次运行创建独立实验目录，保存best/last checkpoint、配置、训练日志、最佳验证指标及预测、Loss与RankIC曲线。四模型脚本生成 `validation_comparison.csv`。细节见[统一训练与评估说明](../models/screening/training/README.md)。

模型选择采用Validation Mean RankIC。每个日期、行业独立计算Spearman，组内最低股票数默认3，先平均同日有效行业，再平均有效日期。RankICIR不年化。测试集只用于样本一致性检查。

## 当前验证结果与限制

已完成四模型在本机Apple GPU MPS上的单种子试点训练。最佳Validation Mean RankIC依次为Factor MLP 0.0060、Stock LSTM 0.1984、LSTM + Factors 0.0679、Industry-Aware LSTM 0.0777。这些值来自相同验证样本和本项目定义的聚合口径。

股票池持续上市筛选存在幸存者偏差。历史行业归属及财报原始披露版本缺少完整独立归档，PIT证据仍有局限。当前仅覆盖小规模试点，尚未完成多种子、全池或测试集效果评估。Runner尚未提供恢复随机状态的断点续训入口，checkpoint manager支持加载模型及optimizer状态。详细数据审计见[行业模型检查报告](../models/screening/industry_aware_validation.md)。

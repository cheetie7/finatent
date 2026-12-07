# Industry-Aware LSTM 检查报告

本报告针对当前 24 只股票试点经既有 Dataset 筛选后的输入。审计逐批遍历 Train、Validation、Test，原始特征表和样本筛选规则沿用现有实现。

| 切分 | 样本 | 四组输入缺失率 | NaN | Inf | 类型 |
|---|---:|---:|---:|---:|---|
| train | 5596 | 全部 0% | 0 | 0 | float32 |
| validation | 2809 | 全部 0% | 0 | 0 | float32 |
| test | 3338 | 全部 0% | 0 | 0 | float32 |

检查逐条使用股票代码、预测日期和行业代码关联标准特征表，行业值与 Dataset Tensor 完全一致。同一行业、同一预测日期的行业特征一致。未发现 Mask 字段。

Proposed Model 和 LSTM + Factors 引用相同数据配置并沿用同一个 Dataset，单元测试独立比较三个 split 的全部样本 ID。样本 ID 按股票、预测日期、行业排序后计算 SHA-256，便于后续比较。

| 切分 | 样本 ID SHA-256 |
|---|---|
| train | `efbddf43f277cb919ff76682ad52a804c5dcb04129fbbe0690bc50c3b379abc3` |
| validation | `b4ecf6d10b9ae059cd1b14db7de47aec17ec9ee1464dbf94f94dae09d5bacca5` |
| test | `674e13d88ce26158e84005ac15023133f25199f2d3927c6afbc8d150b790522f` |

PIT 检查确认标准源文件哈希与特征 manifest 一致，行业基本面检查日期与报告期均未晚于预测日期。采集及聚合代码只使用供应商更新后的可用交易日，按历史归属聚合，使用保存的训练期缩放参数。模型 forward 只接收四组特征，标签独立用于 loss。

以下证据限制仍然存在，因此该检查不能视作完整的历史披露版本认证。

- 供应商更新日用于限制可用时间，但原始财报披露版本缺少独立历史归档。
- 行业归属使用历史生效区间，逐次修订及当时公开时间的证据仍不完整。
- 历史指数与估值可能含供应商后续修订，当前数据未保存其逐次版本。
- 输入含当日收盘信息，适用于收盘后预测。
- 股票池按 2025 年末持续上市状态筛选，存在回顾性的幸存者偏差。

默认参数总数 33,873，全部可训练。TimeSeriesEncoder 18,944，FactorEncoder 3,424，IndustryEncoder 1,616，MarketEncoder 32，FusionHead 9,857。

真实训练 batch 形状依次为 [32,60,8]、[32,20]、[32,8]、[32,3]。分支输出为 [32,64]、[32,32]、[32,16]、[32,8]，融合为 [32,120]，输出为 [32,1]。标签从 [32] 显式转换成 [32,1]。

单个训练 batch 执行三步 HuberLoss 与 AdamW，配置复用 Factor MLP。五个组件每步都获得非零有限梯度并更新参数，更新后的参数及预测均为有限值。测试只审计验证和测试集输入，训练 smoke 只使用 train。

运行方式：

```sh
.venv/bin/python -m models.screening.audit_industry_inputs
.venv/bin/python -m models.screening.smoke_industry_aware_lstm
.venv/bin/python -m unittest discover -s tests -v
```

# 统一训练与评估

`registry.py` 将四个原模型适配成 `model(batch)`，只传入各自需要的特征。`alignment.py` 检查三个切分的样本 ID、重复记录、标签和行业元数据，任何差异都会抛错并保留具体记录。`trainer.py` 使用 HuberLoss、AdamW、完整验证集的行业日期 RankIC、early stopping 和 best/last checkpoint。`checkpoint.py` 原子保存和加载状态。`runner.py` 创建独立实验目录并写出配置、日志、最佳验证预测与指标及样本对齐摘要。

小批量验收从仓库根目录运行：

```sh
.venv/bin/python -m models.screening.training.runner --model factor_mlp --smoke --output-dir /tmp/finatent-experiments
.venv/bin/python -m models.screening.training.runner --model stock_lstm --smoke --output-dir /tmp/finatent-experiments
.venv/bin/python -m models.screening.training.runner --model lstm_factors --smoke --output-dir /tmp/finatent-experiments
.venv/bin/python -m models.screening.training.runner --model industry_aware --smoke --output-dir /tmp/finatent-experiments
```

`config/experiment.yaml` 配置模型、输出路径、设备、种子、epoch、学习率、权重衰减、Huber delta、early stopping 的 patience/min_delta、梯度裁剪以及指标参数。批次、shuffle 与 worker 设置复用模型所引用的 `config/screening.yaml`。正式运行模式读取 training 设置，`--smoke` 只覆盖为两轮、每轮两个训练 batch。验证仍遍历完整验证集，保证完整日期行业分组。测试集只参与样本一致性检查。

`metrics.py` 的 RankIC 为每个交易日和行业组内的平均秩 Pearson 相关，等价于含并列值的 Spearman。组内样本数默认至少 3。任一预测或标签非有限、组过小、元数据缺失、预测或标签为常数的组均计为无效组。报告有效组数量、总组数、覆盖率及各类无效原因。MAE/RMSE 使用所有预测和标签均有限的记录。

Mean RankIC 先对同一天有效行业的 RankIC 等权平均，再平均有效交易日。RankICIR 为每日行业平均 RankIC 的均值除以其样本标准差，采用 ddof=1，不年化。标准差为零或有效组不足两组时返回 null。Positive RankIC Ratio 统计有效日期内行业平均 RankIC 严格大于零的比例。

Top-K 与 RankIC 采用相同的有效组，每组按预测降序、股票代码升序确定并列顺序，取 min(K,组大小) 只股票。Top-K Excess Return 为这些股票真实行业超额收益的组内均值再跨组等权平均。Top-K Hit Ratio 为真实行业超额收益严格大于零的比例再跨组等权平均。组数量口径与 RankIC 相同。

best checkpoint、validation_metrics 和 validation_predictions 对应最佳验证 RankIC 的同一 epoch，last checkpoint 对应最后执行的 epoch。训练结束后恢复最佳模型和对应 optimizer。checkpoint 包含模型名、模型配置、训练配置、seed、epoch、最佳验证 RankIC 及模型与 optimizer 状态。若没有可用于选择的验证 RankIC，则保留 last 和日志并明确失败。checkpoint 加载只应使用自己生成的可信文件。

当前评估值来自试点与极少训练步数，供验证工程流程。输入数据已有的 PIT 证据限制仍见 `models/screening/industry_aware_validation.md`。

## 正式训练

正式配置为 `config/experiment_formal.yaml`，loader override 使用 batch size 64，AdamW、HuberLoss、学习率 1e-3、最多100轮、patience 10、seed 42。正式设备设为 Apple GPU 的 mps，也可配置为 cpu 或 cuda。MPS 运行需要宿主环境允许访问 Metal GPU。数据划分与模型引用沿用既有配置。

```sh
.venv/bin/python -m models.screening.training.runner --config config/experiment_formal.yaml --model factor_mlp
.venv/bin/python -m models.screening.training.runner --config config/experiment_formal.yaml --model stock_lstm
.venv/bin/python -m models.screening.training.runner --config config/experiment_formal.yaml --model lstm_factors
.venv/bin/python -m models.screening.training.runner --config config/experiment_formal.yaml --model industry_aware
./scripts/train_four_models.sh
```

Shell 脚本为四次运行建立新的批次目录，每个模型使用独立实验目录，全部完成后生成 `validation_comparison.csv`。每个目录保存 Loss 与 Validation Mean RankIC 两张 PNG 曲线。验证指标包含逐日期行业 RankIC 和样本数量、各行业汇总、有效组与日期数量。任何一轮没有有效验证 RankIC 时立即报错。

现有 checkpoint manager 支持恢复模型及 optimizer 状态。Runner 当前从新实验开始，尚未提供断点续训入口及随机状态恢复。正式模型对比结果仅覆盖当前试点数据。

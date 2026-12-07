# 股票排序数据加载

在仓库根目录使用已有阶段 2 产物加载：

```python
from models.screening.dataloader import build_dataloaders

loaders = build_dataloaders("config/screening.yaml")
batch = next(iter(loaders["train_loader"]))
print(batch["stock_sequence"].shape)
print(loaders["train_loader"].dataset.statistics)
```

配置路径相对于仓库根目录解析，也接受绝对路径。传入字典时需提供同样字段。默认训练批次打乱，验证与测试按预测日期、股票代码排序。每次重新调用构建函数都会从配置种子开始，连续迭代同一个训练 loader 则产生可复现的不同轮次排列。工作进程使用 PyTorch 派生种子初始化 NumPy 和 Python 随机状态。多进程使用场景应将构建和迭代代码置于 `if __name__ == "__main__":` 下。

Dataset 从 manifest 读取特征组顺序，复用已保存的标准化数值，使用交易日历取包含预测日在内的连续 60 个交易日。验证和测试窗口可读取先前时期的特征。所有 Tensor 使用 float32，股票代码、日期和行业代码以字符串返回，默认 collate 后仍可用于分组。

缺失策略采用 skip。窗口内任何股票行缺失、停牌或未知交易状态，或者任一序列值与预测日静态特征非有限时，跳过样本。标签沿用阶段 2，检查起止交易日和切分边界，保留被拒原因及各行业计数。上游已排除的标签计入阶段 2 的 splits 表，Dataset 的 rejected 统计针对阶段 2 eligible 候选行。

当前已有的是固定股票池的 24 只试点产物。银行股缺同口径 ROIC、毛利率，严格完整输入规则会排除这些样本。全池验证需要先有完整股票池的阶段 2 产物，然后配置其路径。

当前试点验证结果：

| 切分 | 阶段 2 候选 | 完整输入样本 | 电子 | 食品饮料 |
|---|---:|---:|---:|---:|
| train | 11208 | 5596 | 2604 | 2992 |
| validation | 5328 | 2809 | 1033 | 1776 |
| test | 5352 | 3338 | 1554 | 1784 |

批次默认输出形状依次为 `[32,60,8]`、`[32,20]`、`[32,8]`、`[32,3]` 和标签 `[32]`。最后一个不足 32 的批次保留。运行 `.venv/bin/python -m unittest discover -s tests -v` 可以复核 Dataset 的窗口、对齐、维度、缺失行为和可复现性。

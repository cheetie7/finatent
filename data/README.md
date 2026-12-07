# 历史数据与特征管线

在仓库根目录运行以下命令。数据管线独立于公司研究工作流。

| 目录 | 用途 |
|---|---|
| `historical/` | BaoStock 与 AKShare 查询、证据文件导入、Parquet 缓存、标准化和质量检查 |
| `pipeline/` | 补充历史市值、指数与财务数据，计算特征、标签和切分 |
| `raw/` | 供应商原始 Parquet 与请求元数据 |
| `cache/` | 申万历史归属、代码映射和其他本地证据 |
| `normalized/` | 标准化历史数据与补数报告 |
| `processed/` | 特征、标签、切分及特征清单 |

## 从查询到特征

1. 建立历史行情、财务、固定股票池和行业归属。证据文件说明见[历史采集说明](historical/README.md)。

   ```sh
   .venv/bin/python -m data.historical --warmup --audit-open \
     --sw-events data/cache/StockClassifyUse_stock.xls \
     --sw-mapping data/cache/sw_pilot_mapping.csv \
     --sw-2021-snapshot data/cache/SwClass_2021_July.xlsx \
     --sw-units data/cache/sw_pilot_units.csv
   ```

   历史采集返回退出码 1 时，查看 `data/normalized/pilot_2019_2025/quality.json`。只要本次所需的标准表已经产出，可以继续补数与构建特征。

2. 补充个股市值和财务、中证800行情、申万估值与行业基本面。

   ```sh
   .venv/bin/python -m data.pipeline.supplement
   .venv/bin/python -m data.pipeline.supplement_industry
   ```

3. 仅使用本地标准数据计算与验证特征。已有补齐后的标准数据时，可直接执行这一步。

   ```sh
   .venv/bin/python -m data.pipeline.build_features
   .venv/bin/python -m data.pipeline.validate_features
   ```

特征顺序、来源、缺失口径和训练期缩放参数记录在 `processed/feature_manifest.json`。计算与复核细节见[特征管线说明](pipeline/README.md)。

# 第一阶段历史数据

股票池固定为 2020-01-02 的沪深300与中证500历史成分并集。以 BaoStock 的 IPO 和退市日期筛选 2020-01-01 至 2025-12-31 持续上市的证券。指数后来调入、调出不会改变试点名单。默认从银行、食品饮料、电子各选 8 只，优先覆盖两个子指数和两家交易所，再按代码排序。持续上市是截至 2025 年末的回顾性筛选，因此该样本存在幸存者偏差。

## 运行

在项目根目录安装 `requirements.txt`，然后运行：

```sh
.venv/bin/python -m data.historical --warmup --audit-open \
  --sw-events data/cache/StockClassifyUse_stock.xls \
  --sw-mapping data/cache/sw_pilot_mapping.csv \
  --sw-2021-snapshot data/cache/SwClass_2021_July.xlsx \
  --sw-units data/cache/sw_pilot_units.csv
```

本地试点使用了上述证据文件。另一个工作区可从 [申万分类下载中心](https://www.swsresearch.com/institute_sw/allIndex/downloadCenter/industryType) 获取 [个股历史归属](https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls)、[2021 版字典](https://www.swsresearch.com/swindex/pdf/SwClass2021/SwClassCode_2021.xls) 和 [2021 年 7 月归档](https://www.swsresearch.com/swindex/pdf/SwClass2021/SwClass.rar)。`--sw-2021-snapshot` 接受归档中的 A 股工作簿。它只确认旧归属代码与该归档一致、且变更表在版本切换时无新记录的股票，从归档日期起生效。缺少可验证证据的区间保留为空。

- `--baseline` 可传入已核验的 2020-01-02 基准 CSV，列为 `ticker,index_code,snapshot_date,source_ref`。省略时使用 BaoStock 的日期查询。开源 CSV 用于审计差异。
- `--sw-events` 接受官方 XLS，或列为 `symbol,start_date,industry_code,update_time,source_ref` 的历史事件 CSV。省略时调用 AKShare 的官方历史事件接口。
- `--sw-mapping` 的列为 `source_industry_code,taxonomy_version,sw_l1_code,sw_l1_name,mapping_from,mapping_to,source_ref`。`sw_l1_code` 使用六位申万指数代码。试点字典采用 2021 年官方字典与 [一级行业指数代码对照](https://v6.bigquant.com/data/datasources/cn_stock_industry_index_mapper)，旧版映射仅覆盖试点所需的代码。
- `--sw-units` 的列为 `index_code,volume_multiplier,amount_multiplier,source_ref`。空倍数表示标准表保留 null，原始数值仍在缓存中。
- `--financial-evidence` 的列为 `version_id,source_ref`。只登记已逐条与当时披露版本核对的记录。使用 `data.historical.normalize.financial_as_of` 读取报告期内截至指定交易日可用的版本。
- 省略 `--warmup` 时，观察值从 2020 年开始。对临时服务错误最多尝试三次，成功与有效空响应按请求落盘。用原参数重跑会复用缓存。退出码 1 表示仍存在验收缺口，可从 `quality.json` 检查原因和可用表。

## 输出与时间口径

`data/raw/<provider>/<version>/<dataset>/` 保留源字段和请求元数据。`data/normalized/pilot_2019_2025/` 保存基准成分、上市状态、试点名单、交易日历、股票日线及估值、分接口季频财务、申万归属和指数日线。完整性报告记录每表行数、日期范围、空值、重复键、冲突，以及按标的的交易日或季度缺口。

股票代码统一为 `600000.SH` 形式，日期使用 Parquet date32。股票金额为元、成交量为股、比例为小数。季频指标保留 BaoStock 字段定义，`netProfit` 为净利润，`epsTTM` 为滚动每股收益，现金流比率保留原指标，财务数据不推算未提供的现金流绝对额。

行业归属使用官方计入日期，保留源更新日期。源更新日期含有后续维护信息，归属表提供历史生效口径，逐日可见性仍需当时的公告证据。财务公告日期和报告期独立保存。对已验证版本，`available_from` 是公告日期之后的首个交易日。原始财务记录可含 2026 年公告的 2025 年报，其 2025 年可用日期为空。

回归检查：

```sh
.venv/bin/python -m unittest discover -s tests -v
```

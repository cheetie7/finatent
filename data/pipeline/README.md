# 阶段 2 本地特征管线

检查输入 `data/normalized/pilot_2019_2025` 及其原始缓存。24 只股票共有 40,776 条日线和每日估值。股票行情存不复权 OHLC，但保留交易所发布的除权除息参考前收价 `preclose`。本地 181 行的参考前收价与上个交易日实际收盘相差超过 0.001 元。用 `close/preclose-1` 重算的收益和供应商 `pct_change` 最大绝对差约为 5.82e-7。以下清单按 39 个模型输入位置统计。

| 分组 | 可计算 | 缺失字段及处理 |
|---|---|---|
| 股票时序 8 | daily_return、high_low_range、volume_change、turnover_rate、trading_amount、pe_ttm、pb | market_cap 缺日频总市值或可核验的当日总股本 |
| 个股动量 4 | momentum_5d、momentum_20d、momentum_60d、momentum_120d | 以参考前收价链式复权 |
| 个股风险 3 | volatility_20d、volatility_60d、max_drawdown_60d | 统一交易日窗口 |
| 个股流动性 3 | turnover_mean_20d、volume_ratio_20d、amihud_20d | 成交额用人民币元 |
| 个股估值 3 | pe_ttm、pb、ps_ttm | 负和零 PE 默认留空，可配置保留 |
| 个股质量 4 | 当前无 | roe、gross_margin 有源列但无可核验披露版本。roic 缺源字段。cfo_to_net_income 缺经营现金流金额及归母净利润同口径金额 |
| 个股成长 2 | 当前无 | revenue_yoy 缺可比累计营业收入。net_income_yoy 有 YOYPNI 但无可核验披露版本 |
| 个股规模 1 | 当前无 | log_market_cap 缺市值 |
| 行业 8 | industry_return_20d、industry_return_60d | industry_pe、industry_pb 缺历史估值。industry_revenue_growth、industry_net_income_growth、industry_gross_margin、industry_roe 缺可核验的行业历史财务和完整成分财务 |
| 市场 3 | market_turnover_20d 使用试点股票日换手率等权均值的 20 日均值 | market_return_20d、market_volatility_20d 缺中证800历史日线 |
| 标签 | 有新版行业归属、同起止日行业收盘和连续股票收益的样本可计算 | 旧版行业、未来价格不可用、跨切分边界的记录保留空标签并排除 |

申万2021行业归属使用官方历史有效区间。新版行业指数于 2021-12-13 推出。指数动量和标签以该日为指数观察起点，避开旧版和不可核验的回溯点位。财务只使用阶段 1 标记了严格 `available_from` 的版本，且最早从公告后的交易日生效。行业归属使用当时生效的历史档案，逐条修订的公开时点仍无独立证据。

[参考前收价定义](https://github.com/zxygithub/baostock/blob/master/docs/pythonAPI.md#历史行情指标参数) · [申万分类修订说明](https://wxweb.swsresearch.com/swsreport/2021_08/328340.pdf) · [申万指数推出日期](https://www.jjckb.cn/2021-12/22/c_1310387965.htm)

## 运行与复核

在仓库根目录运行：

```sh
.venv/bin/python -m data.pipeline.build_features
.venv/bin/python -m data.pipeline.validate_features
.venv/bin/python -m unittest discover -s tests -v
```

构建只读本地 Parquet。默认输入 `data/normalized/pilot_2019_2025`，默认输出 `data/processed`，可以用 `--source` 和 `--output` 指定路径。若未来补充已核验的中证800日线，`csi800_daily_bar.parquet` 读取 `index_code,trade_date,close` 和可选的比例口径 `turnover`。若补充已核验财报，`financial_statements.parquet` 读取 `ticker,report_period,announcement_date,available_from,period_basis,roic,revenue_ytd_cny,net_income_parent_ytd_cny,cfo_ytd_cny`。金额字段以元计，ROIC 为小数，累计口径用 `YTD`。

`features.parquet` 有三个标识列及 39 个有序数值列。八个 `ts__` 列用于按股票和统一交易日取连续 60 行。2019 年行只用于提供历史上下文，保留在特征表，标签及切分表从 2020 年开始。其他分组与列顺序以 manifest 为准。成交额与市值用 log1p，Amihud 先换算到每十亿元再用 log1p，个股规模因子按定义用自然对数。训练日期的 20 日终点也必须在训练期。仅用这些训练日期拟合 winsor 分位点及 z-score 参数。全空列保留 null。

`labels.parquet` 保存目标日期与原始超额收益。基准行业采用起点 (t) 的归属。两个收益都使用统一交易日历上的 (t) 与 (t+20)。股票收益要求区间内的复权链完整，且两个端点的股票都有交易。跨切分边界、超出样本期或所需数据不可用的目标为空。`splits.parquet` 中 `eligible=true` 的行具有标签与连续 60 个交易日的股票历史，特征缺失由 manifest 报告。训练、验证和测试输入应只读取各自的 `split`，并按键关联所需特征。

`feature_manifest.json` 保存输入 SHA-256、特征公式与源字段、原始单位、各期缺失率、输出缺失率、训练拟合区间、winsor 参数、均值和标准差。连续上市样本使用了 2025 年末状态，因此存在幸存者偏差。

## 补数后的数据版本

前面的可用性表记录了原始阶段 1 输入的基线。补数后，39 个特征位都在试点中有可用观测及训练期缩放参数。以下命令重新构建，已成功的请求由原始 Parquet 缓存复用：

```sh
.venv/bin/python -m data.pipeline.supplement
.venv/bin/python -m data.pipeline.supplement_industry
.venv/bin/python -m data.pipeline.build_features
.venv/bin/python -m data.pipeline.validate_features
```

- 东方财富每日估值补总市值，按该日收盘价乘当日总股本核对单位。中证指数官网补 000906 历史收盘价。市场换手率继续使用试点等权口径。
- 东方财富财务指标与现金流量表分别保留公告日、供应商更新日及可用交易日。当前返回的版本从供应商更新日后的首个交易日起生效。原始版本若已被供应商覆盖，则该期间可能只有更早报告可用。同比使用同一股票去年同期的累计金额，现金流比率使用同一累计报告期的金额。
- 申万官方日报补历史 PE、PB 和收盘点位。行业基本面按每月首个交易日的历史有效申万归属与可用财报计算。每项指标选择至少覆盖 80% 可核验上市状态、且在该报告期已上市的历史成员的最新共同累计报告期。同比对同一组成员先加总再计算，毛利率采用毛利合计除以营业总收入合计，ROE 使用等权成员 ROE。标准表保留各指标实际报告期、覆盖率与月度检查日期。
- 银行股的 ROIC、个股毛利率和银行行业毛利率缺供应商同口径数值，继续保留空值。2021 版申万指数启用前的行业特征也保留空值。

来源和缺口见 `supplement_quality.json`、`industry_supplement_quality.json` 和 `feature_manifest.json`。 [东方财富估值与财务](https://data.eastmoney.com/) · [中证800](https://www.csindex.com.cn/zh-CN/indices/index-detail/000906) · [申万官方指数日报](https://www.swsresearch.com/institute_sw/allIndex/analysisIndex)

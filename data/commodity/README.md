# 商品与历史股票池（独立阶段）

## Training Readiness Audit

`FourBranchCommodityDataset` 将已有 Commodity、Stock、Factor V2、Fundamental V1 组合为四路输入，并在读取时应用既有 Train 拟合的 Commodity/Stock scaler。Factor V2 与 Fundamental V1 继续使用各自 Train scaler；缺失项保留 mask。审计只写 `training_readiness.json` 和 `training_readiness_report.md`，不改原始数据、特征和标签。

```sh
.venv/bin/python -m unittest discover -s tests -v > data/commodity/training_readiness_tests.log 2>&1
.venv/bin/python -m data.commodity.training_readiness_audit --test-log data/commodity/training_readiness_tests.log
```

```python
from data.commodity.fundamental_dataset import FourBranchCommodityDataset
sample = FourBranchCommodityDataset(commodity="copper", split="train")[0]
# commodity_x [60,4], stock_x [60,6], factor_x [12], fundamental_x [4,6]
```

审计区分探索性训练与严格 PIT 正式实验；Fundamental 仍保留原公告版本核验状态。

## Stage 2.3 Fundamental V1 版本与季度输入

`fundamental_v1.py` 从本地财报缓存和巨潮原始年报、季报 PDF 生成独立的报告期特征、逐特征 mask、版本审计、Train-only 缩放参数及质量报告。实际采用 6 项：ROE、累计毛利率、累计归母净利率、负债率、流动比率、现金比率；ROIC 来源定义未核实，未凑成 7 维。`FundamentalV1Dataset` 在预测日期动态选取最近四个报告期，输出 `[4,6]`、季度/特征 mask、报告及公告日期、报告年龄和来源状态；默认使用已有 Factor V2。

```sh
.venv/bin/python -m data.commodity.fundamental_v1
.venv/bin/python -m unittest tests.test_commodity_fundamental_v1 -v
```

刷新 2020—2025 年原公告与版本审计时，先在可访问巨潮的网络环境对每个年份运行：

```sh
.venv/bin/python -m data.commodity.fundamental_quarterly_sources --year 2025
.venv/bin/python -m data.commodity.fundamental_quarterly_verify --year 2025
.venv/bin/python -m data.commodity.fundamental_v1 --refresh-originals
```

```python
from data.commodity.fundamental_dataset import FundamentalV1Dataset
ds = FundamentalV1Dataset(commodity="copper", split="test")
sample = ds[0]  # fundamental_x [4,6], fundamental_quarter_mask [4]
```

本版**未达到严格 PIT 的正式训练条件**：2020—2025 年前三季原件已取得 1,155 份，原公告可定位的字段与缓存值一致时才按公告次一交易日开放；差异值和无法可靠抽取的字段保留未核实状态。供应商 UPDATE_DATE 不视为首次公开日期。YTD 利润率不作差分，资产负债比率使用期末值。完整限制、差异证据和逐商品/股票时效统计见 `fundamental_v1/` 两份报告及 JSON 清单，以及各年 `raw/cninfo/quarterly_<year>/quarterly_<year>_verification_report.md`。

## Stage 2.3 Fundamental 数据可行性审计

只读检查 66 只股票的财务指标、利润表、资产负债表、现金流摘要及原始缓存，逐项核算候选经营财务特征的原始字段覆盖、`available_from` 可用性、四季连续性和商品经营暴露。输出在 `fundamental_audit/`，仅有 Markdown 和 JSON，不生成 Fundamental 特征或更改其他分支。

```sh
.venv/bin/python -m data.commodity.fundamental_availability_audit
.venv/bin/python -m unittest tests.test_commodity_fundamental_audit -v
```

当前缓存的 2025 利润表、财务指标与现金流虽然有公告日期，供应商更新时间却落在 2026 年；审计按已有规则不把这些值回填给 2025 预测。报告单列原始记录数、严格时点可用数及原始财务指标缓存的额外直接指标。商品分部收入占比无可用时点，不能当成逐商品收入占比。

## Stage 2.2 Factor V2

从现有 BaoStock 股票日线、复权事件和历史估值独立生成 12 项 Factor V2；不会重建 Stage 2 初版特征、标签或 Commodity 数据。原始字段覆盖见 `factor_v2/factor_data_availability.md`，最终因子表、机器清单、训练期拟合的截尾/缩放参数和报告位于 `factor_v2/`。历史股本、分红、EV/EBITDA 和完整市场指数行情缺失，对应规模、股息和 Beta 因子暂不添加。估值字段的首次发布时间和历史修订策略尚未核实。

```sh
.venv/bin/python -m data.commodity.factor_v2
.venv/bin/python -m unittest tests.test_commodity_factor_v2 -v
```

```python
from data.commodity.dataset import CommodityRankingDataset
ds = CommodityRankingDataset(commodity="copper", split="train", factor_version="v2")
sample = ds[0]  # factor_x [12], factor_mask [12], features [60, 28]
```

默认 `factor_version="v1"` 保持旧版四因子和原有接口。V2 对历史价格只使用当日及以前的值，估值额外滞后一 A 股交易日，模型预测时点假设为 A 股当日收盘后；截尾和缩放只用 Train 日期的唯一股票日记录拟合，Validation/Test 复用保存的参数。缺失值通过 mask 表示，零值仅作张量占位。

## Stage 2.1 合约级收益试验产物

换月问题的后续核验见 `issue_resolution/commodity_rollover_issue_resolution.md`。SHFE 与 INE 的官方域名日报及历史 `ContractBaseInfo` 合约参数已按月缓存到 `issue_resolution/raw_official/`、`issue_resolution/raw_official_params/`；DCE 官方接口未取得有效历史合约行，焦煤明确保留新浪单合约来源。新版每日主力、切换、连续收益和原有四项商品特征仅写入 `issue_resolution/`，不覆盖本节下方描述的初版文件。执行：

```sh
.venv/bin/python -m data.commodity.probe_official_contracts --market SHFE --all-months
.venv/bin/python -m data.commodity.probe_official_contracts --market INE --all-months
.venv/bin/python -m data.commodity.probe_official_contracts --market SHFE --all-months --kind parameters
.venv/bin/python -m data.commodity.probe_official_contracts --market INE --all-months --kind parameters
.venv/bin/python -m data.commodity.probe_official_contracts --market DCE --year 2020 --month 1 --max-days 5
.venv/bin/python -m data.commodity.resolve_rollover_issues
.venv/bin/python -m unittest tests.test_commodity_rollover_resolution -v
```

采集按月份重跑会复用逐日原始响应。正式六商品训练仍须解决焦煤官方来源和行情首次发布时间问题。历史参数的 `EXPIREDATE` 与官方日报末行一致时才标记为已核对；无法确认的合约保留 `unknown`。

采集器先验证 `ak.get_futures_daily` 的 SHFE、INE、DCE 接口。当前安装的 AKShare 版本不接受 `index_bar` 参数；DCE 交易所接口无法返回有效 JSON，SHFE/INE 单日能返回数据但批量请求停滞，因此完整的六品种重建使用 AKShare 的新浪**单合约**历史接口。交易所已成功取得的零散原件也保留，未与新浪数据拼接。运行：

```sh
.venv/bin/python -m data.commodity.collect_contracts --market DCE --workers 4
.venv/bin/python -m data.commodity.collect_contracts --market SINA --workers 4
.venv/bin/python -m data.commodity.reconstruct_contract_returns
.venv/bin/python -m unittest tests.test_commodity_contract_returns -v
```

原始合约文件在 `raw/exchange_contracts/`。`futures_contract_raw_manifest.json` 记录来源、原始字段、价格单位、交易日覆盖、缺失和主力切换质量；`rollover_reconstruction_report.md` 是人工报告。另有六份标准化合约 Parquet、`daily_dominant_contract.parquet`、`rollover_events.parquet`、`continuous_returns.parquet`、`commodity_features_rollover_fixed.parquet` 和 `rollover_sina_comparison.parquet`。新特征按 A 股预测日期保存，并只取严格早于该日期的期货数据。原 Stage 2 的 `features.parquet`、标签和时间划分未被改动。官方最后交易日、供应商修订和行情发布时间仍未核实；新特征暂不自动接入正式训练。

## 当前数据可行性复审

`python -m data.commodity.audit_current` 清点现有 Parquet、价格窗口、字段和来源；`python -m data.commodity.audit_joint` 从现有数据读取并核算 384 种商品／股票／财报窗口组合、逐股标签质量及 Top-K 日期覆盖。两者只读输入，不重新生成特征或标签。输出在 `audit_current/`，分别提供 JSON、CSV 和 Markdown。产销量与单位成本未作为必需特征或筛选条件。

## 初版商品映射

用户确认先按已核实的 2024 年开采业务向前沿用，构建 2020—2025 年初版。运行 `.venv/bin/python -m data.commodity.build_initial_mapping`，输出 `commodity_stock_mapping_initial.parquet`。目前为 49 家、79 条股票商品关联；17 家仅有动力煤或铝土矿等未配置相应可靠价格的开采业务，保留在 66 家股票池元数据中，但不进入可用商品映射。原来的 `commodity_stock_mapping.parquet` 仍是申万行业候选表。

初版表的 `historical_business_assumed_stable=true`、`point_in_time_verified=false`。`valid_from` 只表示本版采用的研究样本区间，**不能解释为该日已有 2024 年报证据**；真正的证据公告日另存于 `evidence_available_date`。这版用于初步可行性分析，正式历史回测仍须逐年核对主营商品及业务变更。Brent 与 SC0 是同一原油业务的不同价格基准；铝土矿不直接映射原铝 AL0，动力煤不映射焦煤 JM0。

## Stage 2 初版特征、标签和 Dataset

Stage 2 最终复审入口：`.venv/bin/python -m data.commodity.final_audit`。它实际创建每个商品和时间分割的 Dataset/DataLoader，检查四分支张量、缺失 mask、同商品同日与同股同日一致性，并仅用 Train 日期拟合每个商品的独立 scaler。报告为 `stage2_initial/final_audit.json` 和 `final_audit.md`，scaler 在 `stage2_initial/preprocessing/`。目前四类分支是商品 [60,4]、股票 [60,6]、估值因子 [4]、最新披露财务快照 [6]；财务季度序列、完整传统量化因子和主力合约换月处理尚未完成。Dataset 暂未自动应用 scaler。

时间划分现为 Train 2020-01-01—2023-12-31、Validation 2024-01-01—2024-12-31、Test 2025-01-01—2025-12-31。依据预测日期分配，60 个市场交易日后的标签终点必须仍在同一分割；历史输入窗口可跨越前一分割，但仅用预测日期之前的信息。构建后运行 `.venv/bin/python -m data.commodity.validate_splits` 验证年末边界与统一交易日历。各商品分割的日期数、股票数、样本数、缺失及跨界剔除数、年度样本数在 `stage2_initial/manifest.json` 的 `split_audit`，逐锚点原因在 `label_boundary_audit.parquet`。当前 Dataset 不拟合归一化统计量；后续若加入 scaler，只能在 Train 拟合，Validation 和 Test 只应用参数。

运行 `.venv/bin/python -m data.commodity.stage2`，在 `stage2_initial/` 生成 `features.parquet`、`labels.parquet`、`manifest.json`。商品价格输入滞后一个市场交易日；股票价格使用复权因子，标签为统一 A 股日历未来第 60 个交易日的复权收盘价收益。标签终点必须在同一 Train、Validation 或 Test 区间。财务指标只使用 `available_from` 已到达的记录；缺失保留为缺失。原始数据不被修改。

```python
from data.commodity.dataset import CommodityRankingDataset
ds = CommodityRankingDataset(commodity="gold", split="train", window=60)
sample = ds[0]  # features: [60, 20], feature_mask, return_60d, ticker, trade_date
```

Dataset 每次只读取一个商品及分割，跳过缺少必需时序字段、停牌或历史窗口不足的样本；可选的估值和财务缺失由 `feature_mask` 标识，数值张量中暂以零占位。尚未做训练集拟合的缩放或异常值截尾。初版映射含向前沿用假设，不能作为无前瞻偏差的正式历史回测依据。

动力煤已从当前研究商品配置、商品元数据和行业候选映射中移除。此前的公开来源探测及原始缓存仅作来源审计保存；煤炭企业不会因此自动关联焦煤。2014 版煤炭行业及 2021 版动力煤行业在缺少可靠商品价格时不生成可用商品映射。

## 开采企业补数结果（2026-12-10）

66 家经 2024 年报核实有开采业务的公司，已补采 BaoStock 日线、估值、复权因子，以及东方财富财务指标、现金流、利润表和资产负债表。下载与审计命令：

```sh
.venv/bin/python -m data.commodity.collect_stock_inputs --kind daily
.venv/bin/python -m data.commodity.collect_stock_inputs --kind factors
.venv/bin/python -m data.commodity.collect_stock_inputs --kind finance
.venv/bin/python -m data.commodity.collect_extended_finance
.venv/bin/python -m data.commodity.collect_historical_reports
.venv/bin/python -m data.commodity.historical_business_evidence
.venv/bin/python -m data.commodity.historical_relation_review
.venv/bin/python -m data.commodity.stock_input_quality
```

补采状态见 `stock_inputs/status_finance.json`、`stock_inputs/extended_finance_status.json` 和 `historical_report_download_status.json`；重算的机器报告及人工摘要见 `stock_inputs/quality.json`、`stock_inputs/quality.md`。目前 66 家有 94,537 条日线、1,134 条复权事件、2,072 条财务指标与现金流、2,072 条利润表、2,064 条资产负债表。全部 132 份扩展财务下载成功。历史年报 2019—2023 年共 314 份已取得，313 份提取出业务段落；紫金矿业 2022 年 PDF 的文字编码使正文提取失败。`historical_relation_review.csv` 给出 2019—2024 年 380 个公司年度的待核实队列，关键词仅为线索，尚未形成经确认的逐商品历史映射。

2025 年经披露确认后的股票池可计算 7,702 个未来第 60 个市场交易日的候选收益起点；这不是正式标签，也不能外推为 2020—2024 年的历史样本。动力煤的可靠完整日频现货序列仍缺失。财务数据的供应商修订日期可能晚于原公告日；仅将按保守时点规则可用的行纳入审计。

## Stage 1.5 数据可行性审计

在仓库根目录运行：

```sh
.venv/bin/python -m data.commodity.feasibility_audit --config config/commodity_audit.yaml
```

该命令是补数之前的基线审计，只读取 commodity 本地表、AKShare 原始期货缓存、旧试点标准表和已有因子，输出 `data/commodity/audit_stage_1_5/audit.json`、`audit.md`。其中“联合有效样本为 0”描述的是旧试点和新股票池没有交集的补数前状态，不是当前补数结果。当前结果以 `stock_inputs/quality.json` 和 `stock_inputs/quality.md` 为准。审计不写正式特征、标签或 Dataset。

配置在 `config/commodity.yaml`。正式区间为 2020-01-01 至 2025-12-31；2019 年 12 月仅用于预热。旧的中证800试点与训练流程不读取本目录。

```sh
.venv/bin/python -m data.commodity prices
.venv/bin/python -m data.commodity sw-fetch
.venv/bin/python -m data.commodity bse-fetch
.venv/bin/python -m data.commodity stocks
.venv/bin/python -m data.commodity business
.venv/bin/python -m data.commodity disclosures
.venv/bin/python -m data.commodity disclosures-cache
.venv/bin/python -m data.commodity business-review
.venv/bin/python -m data.commodity report-passages
.venv/bin/python -m data.commodity screen-2024
.venv/bin/python -m data.commodity pool
.venv/bin/python -m data.commodity audit-2024
.venv/bin/python -m data.commodity thermal-public --max-pages 30
.venv/bin/python -m data.commodity quality
```

`sw-fetch` 直接从配置的申万官方地址下载历史分类和 2021 版行业字典，验证 XLS 文件头，保存原件及 SHA-256 清单。官方文件地址曾返回 508/502；本地有原件时重跑会校验缓存而不联网。本次用户提供的 `SwClass.rar`、`2014to2021.xlsx`、`StockClassifyUse_stock.xls` 已保存到 `data/commodity/raw/swsresearch/`；RAR 内的 2021 版字典和 2021 年 7 月归档亦已保存，文件哈希见该目录 `manifest.json`。

`bse-fetch` 直接抓取北交所公开的新旧代码对照表，保留 HTML、哈希、上市日期、旧新代码及配置中的切换日期。原精选层公司在表中的日期早于北交所开市日期时，`list_date` 取两者较晚者。该表不提供退市日期，北交所记录的 `delist_status_verified=false`，需要逐条核对公告；页面是当前公开表，不能单独保证已退市股票完整。运行 `bse-fetch` 后，`stocks` 会纳入与申万目标行业匹配的北交所候选，并保留 `historical_ticker` 与 `code_switch_date`。

`stocks` 从用户提供的申万历史事件、2021 版字典和 2014→2021 对照表生成带版本生效区间的目标行业字典，不从当前成分倒推历史行业。研究分组与申万三级代码对应关系在配置中。BaoStock `query_stock_basic` 提供沪深上市/退市信息。行业事件的供应商更新日不等于当时公开可知日；严格的历史可见性仍需逐期档案核验。

`business` 缓存东方财富按报告期列出的主营构成（本地生成 `business_segments.parquet`）。`disclosures` 直接从巨潮资讯索引年度报告全文、公告日期及原文 URL（`annual_report_index.parquet`）。`business-review` 以 2025-12-31 当时已公告的最近年报生成 133 家公司的核验队列；关键词位置只是提示，不自动确认。东方财富数据的报告期不是公开可用日，且供应商可能修订；无法从接口确认公告版本，因此 `available_from` 留空。10 家主营构成接口返回失败，均保留状态。新威凌依据北交所上市报道明确为锌粉深加工企业，在配置中单独登记为已核实的加工企业，关联锌但不是锌矿资源生产者。

`disclosures-cache` 使用已保存的巨潮资讯原始公告索引重新解析标题，不发起网络请求，支持“2024年年度报告”“2024年度报告”等写法。`report-passages` 下载年报 PDF 原件到本地缓存，保存 SHA-256、公告日、页码和报告期业务段落，不根据关键词自动确认业务。`screen-2024` 对 2024 年报中可读的业务段落作第一轮人工判读，将开采、开采兼下游、冶炼、加工回收、贸易服务及不相关业务分别写入 `business_screening_2024.parquet`，其余保留 `needs_review`。这张表是截至 2025-12-31 的横截面审阅结果，`evidence_available_date` 是披露日；**不能把 2024 年经营状况倒填到 2020—2024 年的历史样本**。股票级 `resource_producer_2024` 也不表示其每一种候选商品均有自有矿产。逐商品映射和历史分年核验仍待完成。少数官方 PDF 文字编码不可读，另有正文被索引为年报但下载的实际文件是摘要；这些记录保持未核实。

`pool` 按配置中的 `stock_pool_mode: resource_producers` 只保留 66 家已核实有开采业务的公司，生成 `stock_pool.parquet` 和供人工查看的 `stock_pool.csv`。`valid_from` 取年报披露日与上市日中较晚者；`valid_to` 为研究截止日的次日，查询时采用左闭右开区间。这是 2025 年可用的股票池，不是完整的 2020—2025 历史股票池。2020—2024 年尚需逐年核对当时已披露的年报和产业链位置。原始 `stock_universe.parquet` 与候选映射保留作审计，不作为已核实股票池使用。仅有动力煤业务的公司仍可进入业务已核实池，但由于动力煤日频行情不可用，后续构建样本时须按商品数据可用性单独处理。

`audit-2024` 对这 66 家逐只保存 2024 年报的公司级开采证据、公告日期、PDF 页码、原文 URL 和文件哈希，生成 `extraction_audit_2024.csv` 与 Parquet。66 家均能在年报中找到开采业务依据，但证据强弱与业务权重不同：中孚实业的煤矿只是铝业务配套环节，金诚信同时经营矿山服务与自有铜矿，兴业银锡的采矿由其子公司经营。商品映射仍应逐商品核验；例如蓝焰控股是煤层气而非煤炭开采，云铝股份开采铝土矿而 AL0 为原铝价格。此核验只证明 2024 年报所述业务，不能把 66 家倒填为整个 2020—2025 年的历史股票池。

`stock_pool.name` 使用 2024 年报封面上的证券简称；`current_source_name` 保留本次股票基础接口返回的后续名称。两者不同的四只为 `000506.SZ` 中润资源／招金黄金、`600397.SH` 安源煤业／江钨装备、`600759.SH` 洲际油气／ST洲际、`600777.SH` ST新潮／新潮能源。按代码和披露日期对齐，避免后来的简称混入历史股票池。

`thermal-public` 是 Mysteel **公开文章**的候选报价爬虫：仅解析秦皇岛港 Q5500 山西产日报价，缓存原始公开页面和来源哈希；遇到安全验证立即停止，不读取付费内容。输出 `thermal_coal_public_observations.parquet` 和 `thermal_coal_public_status.json` 仅用于来源核验，**不会写入正式的 `prices/thermal_coal.parquet`**。2026-12-09 实测翻到第 11 页即出现安全验证；可见列表最早仅到 2026-11-09，未取得研究期内报价。详见 `thermal_coal_source_audit.md`。

映射表的 `relation_type=industry_candidate`、`business_confirmed=false` 表示仅有行业证据。主营收入占比为空。尤其铝产业尚未区分开采、冶炼和加工，`chain_position=unverified`。石油天然气行业的三种商品都只是候选关联，不能据此认定每家公司均经营三种业务。后续应以带日期的主营业务披露核实，并收窄有效区间。

商品行情原始字段由缓存保留；标准表的 `raw_price` 保持供应商原始报价，不做换月平滑或填充。`available_from` 目前等于交易日，只代表最早可能可用日，供应商实际发布时间尚未验证。主力连续合约换月会导致价格跳变，后续收益特征必须处理。EIA Brent 为美元/桶现货，不与 SC0 合并。EIA Henry Hub 为美国天然气现货美元/百万英热单位，不能当作中国天然气销售价格。CCTD 环渤海动力煤日度现货参考价的历史明细需要登录授权，且官方公告于 2021-05-11 暂停、2023-05-30 恢复发布，不能视为完整的 2020—2025 日频序列；AKShare 的 ZC 现货接口在 2020 与 2025 年探测均为空，故仍保留不可用状态，焦煤不用于替代动力煤。

```python
from data.commodity.loader import CommodityLoader
loader = CommodityLoader('data/commodity')
gold = loader.prices('gold', '2020-01-01', '2020-12-31')
known = loader.prices('gold', as_of='2020-06-30')
related = loader.associated('600000.SH', as_of='2020-06-30')
series = loader.multiple(['gold', 'copper'], as_of='2020-06-30')
pool = loader.stock_pool(as_of='2025-12-31')
```

`quality.json` 汇总实际覆盖、异常、行业及年度股票数、候选映射和来源状态。运行 `quality` 不触发网络请求。失败的采集状态保存在 `source_status.json`。

"""Read-only audit of commodity source series and possible roll jumps."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


NAMES = ("brent", "coking_coal", "copper", "crude_sc", "gold", "lead", "natural_gas", "zinc")
EIA_FILE = {"brent": "RBRTEd.xls", "natural_gas": "RNGWHHDd.xls"}
EIA_URL = {"brent": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls",
           "natural_gas": "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"}


def audit(config="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config).read_text())
    root = Path(cfg["data_dir"])
    universe = pd.read_parquet(root / "commodity_universe.parquet").set_index("commodity")
    source_paths = {}
    for path in (root / "raw" / "akshare").glob("*/commodity_daily/*.parquet"):
        meta = pq.read_metadata(path).metadata or {}
        source = json.loads(meta[b"source"]) if b"source" in meta else {}
        code = source.get("params", {}).get("symbol")
        if code:
            source_paths[code] = (path, source)
    output = []
    for name in NAMES:
        item = universe.loc[name]
        path = root / "prices" / f"{name}.parquet"
        price = pd.read_parquet(path).sort_values("trade_date")
        dates = pd.to_datetime(price.trade_date)
        values = pd.to_numeric(price.raw_price, errors="coerce")
        changes = values.pct_change(fill_method=None)
        threshold = max(0.05, float(changes.abs().quantile(0.99)))
        candidates = []
        for position in np.flatnonzero(changes.abs().ge(threshold)):
            candidates.append({"date": str(dates.iloc[position].date()),
                               "prior_date": str(dates.iloc[position - 1].date()),
                               "prior_price": float(values.iloc[position - 1]),
                               "price": float(values.iloc[position]),
                               "change_ratio": float(changes.iloc[position]),
                               "status": "price_jump_only_not_verified_roll"})
        if name in EIA_FILE:
            raw_path = root / "raw" / "eia" / EIA_FILE[name]
            raw = pd.read_excel(raw_path, sheet_name=1, skiprows=2)
            raw_fields = list(raw.columns)
            raw_source = EIA_URL[name]
            kind = "spot_price"
            recommendation = "核对历史发布日期后可作为现货基准；无需期货换月调整。"
            if name == "natural_gas":
                recommendation += " Henry Hub 是美国基准，不代表中国天然气销售价格。"
            volume = False
            interest = False
            source_dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
            source_close = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
        else:
            raw_path, metadata = source_paths[item.code]
            raw = pd.read_parquet(raw_path)
            raw_fields = list(raw.columns)
            raw_source = "AKShare futures_main_sina -> Sina InnerFuturesNewService.getDailyKLine"
            kind = "main_continuous_adjustment_unknown"
            recommendation = ("暂不将 raw_price 的收益率当作已核实的经济收益；补充每日真实主力合约代码与新旧合约同期收盘价，"
                              "确认上游调整规则后另建有版本记录的序列。")
            volume = "成交量" in raw and raw["成交量"].notna().any()
            interest = "持仓量" in raw and raw["持仓量"].notna().any()
            source_dates = pd.to_datetime(raw["日期"], errors="coerce")
            source_close = pd.to_numeric(raw["收盘价"], errors="coerce")
        matched = price[["trade_date", "raw_price"]].copy()
        matched.trade_date = pd.to_datetime(matched.trade_date)
        source_series = pd.DataFrame({"trade_date": source_dates, "source_close": source_close})
        matched = matched.merge(source_series, on="trade_date", how="left", validate="one_to_one")
        close_mismatch = int(((matched.raw_price - matched.source_close).abs() > 1e-8).sum())
        output.append({"commodity": name, "standard_file": str(path), "raw_file": str(raw_path),
                       "raw_source": raw_source, "source_code": item.code,
                       "raw_fields": raw_fields, "raw_price_meaning": "source daily close" if kind != "spot_price" else raw_fields[1],
                       "standardized_close_mismatches": close_mismatch,
                       "frequency": "daily", "currency": item.currency, "unit": item.unit,
                       "data_type": kind, "rows": len(price),
                       "first": str(dates.min().date()), "last": str(dates.max().date()),
                       "contract_id_per_date_available": False, "expiry_date_available": False,
                       "main_contract_flag_per_date_available": False,
                       "volume_available_raw": bool(volume), "open_interest_available_raw": bool(interest),
                       "adjusted_continuous_field_available": False,
                       "actual_roll_dates": None, "verified_roll_count": None,
                       "provider_adjustment": "not_applicable_spot" if kind == "spot_price" else "unknown_upstream_sina",
                       "akshare_adjustment": "none_in_installed_1.19.1_function" if kind != "spot_price" else "not_applicable",
                       "overlap_old_new_prices_available_locally": False,
                       "single_expiry_history_interface_known": kind != "spot_price",
                       "full_historical_overlap_coverage_verified": False,
                       "jump_threshold_absolute_return": threshold,
                       "jump_candidate_count": len(candidates), "jump_candidates": candidates,
                       "direct_return_feature_use": kind == "spot_price",
                       "recommendation": recommendation})
    report = {"scope": "audit_only_no_source_or_stage2_mutation", "commodities": output,
              "source_notes": ["AKShare 1.19.1 futures_main_sina does not adjust prices in Python; Sina upstream adjustment unknown.",
                               "AKShare documentation describing 88/888 adjustment belongs to another continuous-contract convention and does not prove Sina *0 processing.",
                               "A price jump alone cannot establish a contract change."]}
    (root / "commodity_rollover_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# Commodity Futures Rollover Audit", "",
             "原始商品价格、Stage 2 特征和股票标签均未修改。候选跳变不是已确认换月。", "",
             "| 商品 | 类型 | 来源代码 | 原始记录 | 合约ID/到期日 | 调整状态 | 已确认换月数 | 跳变候选 | 直接用于现有收益特征 |",
             "| --- | --- | --- | ---: | --- | --- | --- | ---: | --- |"]
    for row in output:
        roll_count = "不适用" if row["data_type"] == "spot_price" else "未知"
        lines.append(f"| {row['commodity']} | {row['data_type']} | {row['source_code']} | {row['rows']} | 无 | {row['provider_adjustment']} | {roll_count} | {row['jump_candidate_count']} | {'可（现货口径）' if row['direct_return_feature_use'] else '暂不建议'} |")
    lines += ["", "六种国内主连的原始字段均为日期、开高低收、成交量、持仓量、动态结算价；标准表仅保存日期与收盘价格及来源信息。",
              "EIA Brent 与 Henry Hub 原始文件为日期和现货价格两列，没有成交量、持仓量或合约。", "",
              "## 逐商品处理建议", ""]
    for row in output:
        lines.append(f"- **{row['commodity']}**：{row['recommendation']} 原始文件：`{row['raw_file']}`；币种/单位：{row['currency']}/{row['unit']}。")
    lines += ["", "## 证据边界", "",
              "本地新浪主连数据没有逐日真实合约代码、到期日、旧新合约同期价格或已调整连续价格字段，因此不能计算确证换月次数、日期和价差。",
              "AKShare 本地函数无复权代码，但新浪上游是否平滑未知。不同月份单合约历史接口存在，不代表 2020—2025 旧新主力重叠数据已取得或可复原每日主力身份。",
              "跳变候选阈值是 max(5%, |日收益|的99分位)，只作人工核验队列；每条日期、前后价格及比例见 JSON。", ""]
    lines += ["数据来源说明：[AKShare 期货文档](https://github.com/akfamily/akshare/blob/main/docs/data/futures/futures.md)、[EIA Brent](https://www.eia.gov/dnav/pet/hist/rbrted.htm)、[EIA Henry Hub](https://www.eia.gov/dnav/ng/hist/RNGWHHDD.htm)。AKShare 文档中 88/888 连续合约平滑规则不能直接套用到本项目新浪 *0 主连。", ""]
    (root / "commodity_rollover_audit.md").write_text("\n".join(lines))
    return {"commodities": len(output), "futures_with_verified_roll_dates": 0,
            "jump_candidates": {row["commodity"]: row["jump_candidate_count"] for row in output}}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False))

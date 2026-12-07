"""Reconstruct point-in-time SW2021 industry fundamentals from data.historical members."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data.pipeline.supplement import numeric, timed_records
from data.historical.normalize import add_sw2021_archive, industry_intervals, tickers
from data.historical.providers import Request
from data.historical.storage import Cache, write_parquet


START = pd.Timestamp("2021-12-13")
COVERAGE = 0.80
METRICS = {
    "TOTALOPERATEREVE": "revenue",
    "PARENTNETPROFIT": "net_income",
    "MLR": "gross_profit",
    "ROEJQ": "roe_percent",
}


class EastmoneyIndustryFinancials:
    name = "eastmoney"
    version = "1"

    def fetch(self, request):
        codes = ",".join(f'"{ticker}"' for ticker in request.params["tickers"])
        filters = f"(SECUCODE in ({codes}))(REPORT_DATE>='2020-01-01')(REPORT_DATE<='2025-12-31')"
        url = "https://datacenter.eastmoney.com/securities/api/data/get"
        params = {"type": "RPT_F10_FINANCE_MAINFINADATA", "sty": "APP_F10_MAINFINADATA",
                  "filter": filters, "ps": 200, "sr": "-1,1", "st": "REPORT_DATE,SECUCODE",
                  "source": "HSF10", "client": "PC"}
        rows = []
        page = 1
        while True:
            response = requests.get(url, params={**params, "p": page}, timeout=30)
            response.raise_for_status()
            result = response.json()["result"]
            rows.extend(result["data"])
            if page >= result["pages"]:
                if len(rows) != result["count"]:
                    raise ValueError("Eastmoney returned an incomplete financial batch")
                return pd.DataFrame(rows)
            page += 1


def history(data, codes):
    evidence = data / "cache"
    raw = pd.read_excel(evidence / "StockClassifyUse_stock.xls", dtype="string")
    events = raw.rename(columns={"股票代码": "symbol", "计入日期": "start_date",
                                "行业代码": "industry_code", "更新日期": "update_time"})
    events["source_ref"] = "swsresearch_history"
    archive = pd.read_excel(evidence / "SwClass_2021_July.xlsx", dtype="string")
    mapping = pd.read_csv(evidence / "sw_pilot_mapping.csv", dtype="string", keep_default_na=False)
    membership = industry_intervals(add_sw2021_archive(events, archive), mapping)
    membership = membership.loc[membership["taxonomy_version"].eq("SW2021")
                                & membership["sw_l1_code"].isin(codes)].copy()
    for col in ("valid_from", "valid_to"):
        membership[col] = pd.to_datetime(membership[col])
    reference = next(
        raw for path in sorted((data / "raw" / "baostock").glob("*/security_lifecycle/*.parquet"))
        if len(raw := pd.read_parquet(path)) > 800
    )
    lifecycle = reference.loc[reference["type"].eq("1")].copy()
    lifecycle["ticker"] = tickers(lifecycle["code"])
    lifecycle["listed"] = pd.to_datetime(lifecycle["ipoDate"], errors="coerce")
    lifecycle["delisted"] = pd.to_datetime(lifecycle["outDate"], errors="coerce")
    return membership.merge(lifecycle[["ticker", "listed", "delisted"]], on="ticker",
                            how="left", validate="many_to_one")


def aggregate(periods, cohort, coverage=COVERAGE):
    result = {}
    coverage_data = {}
    for metric in ("revenue_growth", "net_income_growth", "gross_margin", "roe"):
        result[f"industry_{metric}"] = np.nan
        coverage_data[f"{metric}_coverage"] = 0.0
        coverage_data[f"{metric}_report_period"] = pd.NaT
    for period in sorted(periods["report_period"].unique(), reverse=True):
        eligible = cohort.index[cohort["listed"].le(period)]
        if not len(eligible):
            continue
        current = periods.loc[periods["report_period"].eq(period)].set_index("ticker").reindex(eligible)
        prior = periods.loc[periods["report_period"].eq(period - pd.DateOffset(years=1))]
        prior = prior.set_index("ticker").reindex(eligible)
        for metric, field in (("revenue_growth", "revenue"), ("net_income_growth", "net_income"),
                              ("gross_margin", "gross_profit"), ("roe", "roe_percent")):
            key = f"industry_{metric}"
            if pd.notna(result[key]):
                continue
            if metric.endswith("growth"):
                matched = current[field].notna() & prior[field].notna()
                base = prior.loc[matched, field].sum()
                value = (current.loc[matched, field].sum() - base) / abs(base) if abs(base) > 1e-12 else np.nan
            elif metric == "gross_margin":
                matched = current[field].notna() & current["revenue"].gt(0)
                denominator = current.loc[matched, "revenue"].sum()
                value = current.loc[matched, field].sum() / denominator if denominator > 0 else np.nan
            else:
                matched = current[field].notna()
                value = current.loc[matched, field].mean() / 100
            fraction = float(matched.mean())
            coverage_data[f"{metric}_coverage"] = max(coverage_data[f"{metric}_coverage"], fraction)
            if fraction >= coverage and np.isfinite(value):
                result[key] = float(value)
                coverage_data[f"{metric}_coverage"] = fraction
                coverage_data[f"{metric}_report_period"] = period
    return {**result, **coverage_data}


def collect(data):
    source = data / "normalized" / "pilot_2019_2025"
    cal = pd.read_parquet(source / "trading_calendar.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal["is_open"], "trade_date"]).sort_values())
    codes = sorted(pd.read_parquet(source / "sw_index_daily_indicators.parquet")["industry_code"].unique())
    membership = history(data, codes)
    symbols = sorted(membership["ticker"].unique())
    cache = Cache(data / "raw")
    provider = EastmoneyIndustryFinancials()
    batches = [symbols[i:i + 35] for i in range(0, len(symbols), 35)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        chunks = list(pool.map(lambda batch: cache.load(
            provider, Request("sw_constituent_finance", "main_financial_indicators", {"tickers": batch}),
        ), batches))
    raw = pd.concat(chunks, ignore_index=True)
    earnings = timed_records(raw, dates).rename(columns={"SECUCODE": "ticker", **METRICS})
    earnings = numeric(earnings, METRICS.values())
    fields = ["ticker", "report_period", "available_from", "announcement_date", *METRICS.values()]
    earnings = earnings[fields].drop_duplicates()
    keys = fields[:4]
    if earnings.duplicated(keys).any():
        raise ValueError("Conflicting industry-member financial versions")
    earnings = earnings.sort_values(["available_from", "announcement_date"])
    valid_dates = dates[dates >= START]
    checkpoints = valid_dates.to_series().groupby(valid_dates.to_period("M")).first()
    pieces = []
    for code, industry in membership.groupby("sw_l1_code"):
        snapshots = []
        for day in checkpoints:
            active = industry.loc[
                industry["valid_from"].le(day)
                & (industry["valid_to"].isna() | industry["valid_to"].gt(day))
                & industry["listed"].le(day)
                & (industry["delisted"].isna() | industry["delisted"].gt(day))
            ].set_index("ticker")
            visible = earnings.loc[earnings["available_from"].le(day)
                                   & earnings["ticker"].isin(active.index)]
            visible = visible.drop_duplicates(["ticker", "report_period"], keep="last")
            snapshots.append({"checkpoint_date": day, "member_count": len(active),
                              **aggregate(visible, active)})
        daily = pd.DataFrame(snapshots).set_index("checkpoint_date")
        daily["checkpoint_date"] = daily.index
        daily = daily.reindex(valid_dates, method="ffill").rename_axis("trade_date").reset_index()
        pieces.append(daily.assign(industry_code=code, source="sws_membership_eastmoney_asof"))
    frame = pd.concat(pieces, ignore_index=True)
    for col in ("trade_date", "checkpoint_date", *(c for c in frame if c.endswith("_report_period"))):
        frame[col] = frame[col].astype("date32[pyarrow]")
    write_parquet(frame, source / "sw_industry_fundamentals.parquet")
    metrics = [col for col in frame if col.startswith("industry_") and col != "industry_code"]
    result = {"historical_members": len(symbols), "financial_rows": len(earnings),
              "industry_days": len(frame), "coverage_threshold": COVERAGE,
              "non_null_by_industry": frame.groupby("industry_code")[metrics].count().to_dict("index")}
    (source / "industry_supplement_quality.json").write_text(
        json.dumps({**result, "requests": cache.tasks}, ensure_ascii=False, indent=2) + "\n",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    collect(parser.parse_args().data_dir)

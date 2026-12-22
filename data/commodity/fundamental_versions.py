"""Audit local original annual-report headline values against cached vendor values."""
import hashlib
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)


NUMBER = re.compile(r"[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
FIELD_SOURCES = {
    "roe": ("financial_statements", "roe"),
    "roic": ("financial_statements", "roic"),
    "revenue": ("income_statement", "OPERATE_INCOME"),
    "operating_cost": ("income_statement", "OPERATE_COST"),
    "parent_net_profit": ("income_statement", "PARENT_NETPROFIT"),
    "total_liabilities": ("balance_sheet", "TOTAL_LIABILITIES"),
    "total_assets": ("balance_sheet", "TOTAL_ASSETS"),
    "current_assets": ("balance_sheet", "TOTAL_CURRENT_ASSETS"),
    "current_liabilities": ("balance_sheet", "TOTAL_CURRENT_LIAB"),
    "cash": ("balance_sheet", "MONETARYFUNDS"),
}


def _first_number(text):
    matched = NUMBER.search(text)
    if matched is None:
        return None
    value = matched.group().replace(",", "").replace("−", "-").rstrip("%")
    return float(value)


def _pdf_headlines(path):
    reader = PdfReader(path)
    for index in range(min(20, len(reader.pages))):
        try:
            text = reader.pages[index].extract_text() or ""
        except Exception:
            continue
        if index == 0 and "年度报告摘要" in text[:500]:
            return {}, "summary_pdf"
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if "主要会计数据和财务指标" not in text or len(lines) < 10:
            continue
        start = next((i for i, line in enumerate(lines) if "主要会计数据和财务指标" in line), None)
        if start is None:
            continue
        end = next((i for i in range(start + 1, len(lines)) if "分季度" in lines[i] or "季度主要财务" in lines[i]), len(lines))
        section = lines[start:end]
        if len(section) < 5:
            continue
        unit = next((line for line in section[:12] if "单位" in line and any(word in line for word in ("千元", "万元", "元"))), "")
        values = {}
        for pos, line in enumerate(section):
            following = " ".join(section[pos:pos + 3])
            if "revenue" not in values and re.match(r"^营业收入(?:（元）|\(元\))?(?:\s|$)", line):
                found = _first_number(line.split("营业收入", 1)[1])
                explicit_yuan = "（元）" in line or "(元)" in line
                scale = 1 if explicit_yuan else (1000 if "千元" in unit else 10000 if "万元" in unit else 1 if "单位：元" in unit else None)
                if found is not None and scale is not None:
                    values["revenue"] = {"value": found * scale, "page": index + 1, "unit": "CNY", "line": line[:200]}
            if "parent_net_profit" not in values and ("归属于上市公司股东的净利润" in line or "归属于母公司股东的净利润" in line):
                after = following.split("净利润", 1)[1] if "净利润" in following else ""
                found = _first_number(after)
                explicit_yuan = "（元）" in following[:50] or "(元)" in following[:50]
                scale = 1 if explicit_yuan else (1000 if "千元" in unit else 10000 if "万元" in unit else 1 if "单位：元" in unit else None)
                if found is not None and scale is not None:
                    values["parent_net_profit"] = {"value": found * scale, "page": index + 1, "unit": "CNY", "line": following[:200]}
            if "roe" not in values and line.startswith("加权平均净资产收益率"):
                tail = line.split("收益率", 1)[1]
                tail = re.sub(r"^[（(]\s*%\s*[）)]", "", tail).strip()
                found = _first_number(tail)
                if found is not None and -100 <= found <= 100:
                    values["roe"] = {"value": found / 100, "page": index + 1, "unit": "fraction", "line": line[:200]}
        if values:
            return values, "parsed"
    return {}, "headline_not_reliably_extracted"


def extract_local_annual(root):
    index = pd.read_parquet(root / "annual_report_index.parquet")
    index = index.loc[~index.is_summary & ~index.is_h_share].sort_values("announcement_date")
    index = index.drop_duplicates(["ticker", "fiscal_year"], keep="first")
    source_by_key = {(row.ticker, int(row.fiscal_year)): row for row in index.itertuples(index=False)}
    rows = []
    pool = set(pd.read_parquet(root / "stock_pool.parquet").ticker)
    for path in sorted((root / "raw" / "cninfo" / "annual_pdf").glob("*.pdf")):
        ticker, year_text = path.stem.split("_")
        year = int(year_text)
        if ticker not in pool or not 2019 <= year <= 2024:
            continue
        source = source_by_key.get((ticker, year))
        try:
            values, status = _pdf_headlines(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as exc:
            values, status, sha = {}, f"{type(exc).__name__}: {exc}", None
        if not values:
            rows.append({"ticker": ticker, "report_period": pd.Timestamp(year=year, month=12, day=31),
                         "field": None, "original_value": np.nan, "source_pdf": str(path),
                         "source_url": source.pdf_url if source is not None else None,
                         "source_sha256": sha, "announcement_date": pd.Timestamp(source.announcement_date) if source is not None else pd.NaT,
                         "page": None, "unit": None, "extraction_status": status, "source_line": None})
        for field, item in values.items():
            rows.append({"ticker": ticker, "report_period": pd.Timestamp(year=year, month=12, day=31),
                         "field": field, "original_value": item["value"], "source_pdf": str(path),
                         "source_url": source.pdf_url if source is not None else None,
                         "source_sha256": sha, "announcement_date": pd.Timestamp(source.announcement_date) if source is not None else pd.NaT,
                         "page": item["page"], "unit": item["unit"], "extraction_status": status,
                         "source_line": item["line"]})
    return pd.DataFrame(rows)


def version_audit(root):
    originals = extract_local_annual(root)
    pdf_index = originals.sort_values("report_period").drop_duplicates(["ticker", "report_period"])[
        ["ticker", "report_period", "source_pdf", "source_url", "source_sha256", "announcement_date", "extraction_status"]]
    records = []
    for field, (table, column) in FIELD_SOURCES.items():
        vendor = pd.read_parquet(root / "stock_inputs" / f"{table}.parquet",
                                 columns=["ticker", "report_period", "announcement_date", "vendor_update_date", "available_from", column])
        vendor = vendor.rename(columns={column: "current_vendor_value"})
        vendor["report_period"] = pd.to_datetime(vendor.report_period)
        own = originals.loc[originals.field.eq(field)].drop(columns="field") if len(originals) else pd.DataFrame()
        joined = vendor.merge(own, on=["ticker", "report_period"], how="left", suffixes=("_vendor", "_original"), validate="one_to_one")
        joined = joined.merge(pdf_index, on=["ticker", "report_period"], how="left", suffixes=("", "_pdf_record"), validate="one_to_one")
        for column in ("source_pdf", "source_url", "source_sha256", "announcement_date_original", "extraction_status"):
            from_pdf = "announcement_date" if column == "announcement_date_original" else column + "_pdf_record"
            joined[column] = joined[column].combine_first(joined[from_pdf])
            joined = joined.drop(columns=from_pdf)
        original = pd.to_numeric(joined.original_value, errors="coerce")
        current = pd.to_numeric(joined.current_vendor_value, errors="coerce")
        tolerance = np.maximum(original.abs(), current.abs()) * 1e-6 + (1e-4 if field == "roe" else 1)
        matches = original.notna() & current.notna() & (original - current).abs().le(tolerance)
        mismatch = original.notna() & current.notna() & ~matches
        joined["field"] = field
        joined["revision_status"] = np.select([matches, mismatch], ["matches_original_pdf", "differs_from_original_pdf"], default="original_unverified")
        joined["verification_status"] = np.where(matches, "original_value_verified", np.where(mismatch, "original_value_extracted_vendor_differs", "unverified"))
        joined["actual_first_available_date"] = pd.NaT
        joined["source"] = np.where(original.notna(), "CNINFO_original_annual_pdf", "Eastmoney_current_cache_only")
        joined["source_table"] = table
        joined["source_field"] = column
        records.append(joined)
    result = pd.concat(records, ignore_index=True)
    for year in range(2020, 2026):
        quarterly_path = root / "raw" / "cninfo" / f"quarterly_{year}" / f"quarterly_{year}_field_audit.parquet"
        if not quarterly_path.exists():
            continue
        quarterly = pd.read_parquet(quarterly_path)
        quarterly = quarterly.loc[quarterly.field.isin(FIELD_SOURCES)]
        lookup = quarterly.set_index(["ticker", "report_period", "field"])
        for index, row in result.loc[result.report_period.dt.year.eq(year)].iterrows():
            key = (row.ticker, pd.Timestamp(row.report_period), row.field)
            if key not in lookup.index:
                continue
            original = lookup.loc[key]
            result.at[index, "original_value"] = original.original_value
            result.at[index, "source_pdf"] = original.pdf_path
            result.at[index, "source_url"] = original.pdf_url
            result.at[index, "source_sha256"] = original.sha256
            result.at[index, "announcement_date_original"] = original.announcement_date
            result.at[index, "page"] = original.page
            result.at[index, "source_line"] = original.source_line
            result.at[index, "extraction_status"] = original.pdf_parse_status
            result.at[index, "verification_status"] = ("original_value_verified" if original.verification_status == "original_value_verified"
                                                        else "original_value_extracted_vendor_differs" if original.verification_status == "original_value_differs"
                                                        else "unverified")
            result.at[index, "revision_status"] = ("matches_original_pdf" if original.verification_status == "original_value_verified"
                                                    else "differs_from_original_pdf" if original.verification_status == "original_value_differs"
                                                    else "original_unverified")
            result.at[index, "source"] = ("CNINFO_original_quarterly_pdf" if pd.notna(original.original_value)
                                           else "Eastmoney_current_cache_only")
    return result

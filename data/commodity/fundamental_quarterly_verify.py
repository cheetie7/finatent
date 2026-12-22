"""Conservatively extract headline values from original quarterly PDFs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

from data.historical.storage import write_parquet


NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
FIELDS = {"roe": ("financial_statements", "roe"),
          "revenue": ("income_statement", "OPERATE_INCOME"),
          "parent_net_profit": ("income_statement", "PARENT_NETPROFIT"),
          "operating_cost": ("income_statement", "OPERATE_COST"),
          "total_liabilities": ("balance_sheet", "TOTAL_LIABILITIES"),
          "total_assets": ("balance_sheet", "TOTAL_ASSETS"),
          "current_assets": ("balance_sheet", "TOTAL_CURRENT_ASSETS"),
          "current_liabilities": ("balance_sheet", "TOTAL_CURRENT_LIAB"),
          "cash": ("balance_sheet", "MONETARYFUNDS")}

STATEMENT_LABELS = {"operating_cost": "其中：营业成本", "total_liabilities": "负债合计",
                    "total_assets": "资产总计", "current_assets": "流动资产合计",
                    "current_liabilities": "流动负债合计", "cash": "货币资金"}


def _numbers(text):
    return [(float(match.group().replace(",", "").rstrip("%")), match.group().endswith("%"))
            for match in NUMBER.finditer(text)]


def _headline(path, quarter):
    found = {}
    try:
        reader = PdfReader(path)
        pages = min(12, len(reader.pages))
        for page in range(pages):
            lines = [line.strip() for line in (reader.pages[page].extract_text() or "").splitlines() if line.strip()]
            if not any("主要会计数据" in line for line in lines):
                continue
            start = next(i for i, line in enumerate(lines) if "主要会计数据" in line)
            for i in range(start, min(len(lines), start + 65)):
                line = lines[i]
                candidate = line + " " + " ".join(lines[i + 1:i + 3])
                field, label = None, ""
                if re.match(r"^营业收入(?:[（(]元[）)])?\s", line):
                    field, label = "revenue", "营业收入"
                elif line.startswith("归属于上市公司股东的净利") or line.startswith("归属于母公司股东的净利"):
                    field, label = "parent_net_profit", "净利润"
                elif line.startswith("加权平均净资产收益率"):
                    field, label = "roe", "加权平均净资产收益率"
                if field is None or field in found:
                    continue
                if field == "parent_net_profit":
                    cut = candidate.find("润")
                    tail = candidate[cut + 1:] if cut >= 0 else ""
                else:
                    tail = candidate.split(label, 1)[-1]
                tail = re.sub(r"^[（(]元[）)]", "", tail).strip()
                nums = _numbers(tail)
                if not nums:
                    continue
                if quarter == 3:
                    if field == "roe":
                        continue  # The Q3 table often interleaves current-quarter and YTD ROE.
                    first_pct = next((j for j, (_, pct) in enumerate(nums) if pct), None)
                    if first_pct is None or first_pct + 1 >= len(nums) or nums[first_pct + 1][1]:
                        continue
                    value = nums[first_pct + 1][0]
                else:
                    value = nums[0][0]
                if field == "roe":
                    if not nums[0][1] or not -100 <= value <= 100:
                        continue
                    value /= 100
                if field != "roe" and abs(value) < 1000:
                    continue
                found[field] = {"original_value": value, "page": page + 1, "source_line": candidate[:250],
                                "extraction_method": "headline_ytd_q3_after_first_growth_pct" if quarter == 3 else "headline_first_current_column"}
        return found, "parsed"
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _statement(path, quarter):
    """Read only clearly labelled yuan-denominated consolidated statements in Q1/Q3."""
    if quarter == 2:
        return {}
    reader = PdfReader(path)
    texts = [page.extract_text() or "" for page in reader.pages[:min(25, len(reader.pages))]]
    balance_start = next((i for i, text in enumerate(texts) if "合并资产负债表" in text and "货币资金" in text
                          and "单位：元" in text), None)
    profit_start = next((i for i, text in enumerate(texts) if i >= (balance_start or 0) and
                         "合并" in text and "利润表" in text and "单位：元" in text), None)
    found = {}
    for field, label in STATEMENT_LABELS.items():
        if field == "operating_cost":
            if profit_start is None:
                continue
            page_range = range(profit_start, min(profit_start + 3, len(texts)))
        else:
            if balance_start is None:
                continue
            page_range = range(balance_start, min((profit_start + 1) if profit_start is not None else balance_start + 4, len(texts)))
        for page in page_range:
            lines = [line.strip() for line in texts[page].splitlines()]
            labels = (label, "营业成本") if field == "operating_cost" else (label,)
            matched = next((line for line in lines if any(re.match(r"^" + re.escape(name) + r"(?:\s|$)", line)
                                                          for name in labels)), None)
            if matched is None:
                continue
            actual_label = next(name for name in labels if matched.startswith(name))
            nums = _numbers(matched[len(actual_label):])
            if nums and not nums[0][1] and abs(nums[0][0]) >= 1000:
                found[field] = {"original_value": nums[0][0], "page": page + 1,
                                "source_line": matched[:250], "extraction_method": "consolidated_statement_current_column_yuan"}
                break
    return found


def verify(root=Path("data/commodity"), year=2025):
    raw = root / "raw" / "cninfo" / f"quarterly_{year}"
    index = pd.read_parquet(raw / f"quarterly_{year}_index.parquet")
    vendor = {}
    for field, (table, column) in FIELDS.items():
        frame = pd.read_parquet(root / "stock_inputs" / f"{table}.parquet", columns=["ticker", "report_period", column])
        vendor[field] = {(row.ticker, pd.Timestamp(row.report_period)): getattr(row, column)
                         for row in frame.itertuples(index=False)}
    rows = []
    for item in index.itertuples(index=False):
        if item.status != "downloaded":
            continue
        path = Path(item.pdf_path)
        values, parse_status = _headline(path, int(item.quarter))
        try:
            values.update(_statement(path, int(item.quarter)))
        except Exception:
            pass
        for field in FIELDS:
            evidence = values.get(field, {})
            original = evidence.get("original_value", np.nan)
            cached = vendor[field].get((item.ticker, pd.Timestamp(item.report_period)), np.nan)
            tolerance = max(abs(original), abs(cached)) * 1e-6 + (1e-4 if field == "roe" else 1)
            status = "unverified"
            if np.isfinite(original) and np.isfinite(cached):
                status = "original_value_verified" if abs(original - cached) <= tolerance else "original_value_differs"
            rows.append({"ticker": item.ticker, "report_period": pd.Timestamp(item.report_period), "field": field,
                         "announcement_date": pd.Timestamp(item.announcement_date), "original_value": original,
                         "current_vendor_value": cached, "verification_status": status,
                         "pdf_url": item.pdf_url, "pdf_path": item.pdf_path, "sha256": item.sha256,
                         "page": evidence.get("page"), "source_line": evidence.get("source_line"),
                         "extraction_method": evidence.get("extraction_method"), "pdf_parse_status": parse_status})
    frame = pd.DataFrame(rows)
    write_parquet(frame, raw / f"quarterly_{year}_field_audit.parquet")
    summary = {"pdfs": int(index.status.eq("downloaded").sum()), "stocks": int(index.ticker.nunique()),
               "field_status": frame.verification_status.value_counts().to_dict(),
               "by_field": frame.groupby(["field", "verification_status"]).size().unstack(fill_value=0).to_dict("index")}
    (raw / f"quarterly_{year}_field_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [f"# {year} 季报原公告核验", "",
             f"股票 {summary['stocks']} 只，原始 PDF {summary['pdfs']} 份。PDF 原件保留 URL、路径、SHA256 和公告日期。",
             "仅在摘要表中明确定位、且与当前缓存值一致的字段，才按公告后首个 A 股交易日开放；差异值暂不自动用于历史样本。",
             "", "| 字段 | 一致 | 不同 | 未可靠抽取 |", "|---|---:|---:|---:|"]
    for field, counts in summary["by_field"].items():
        lines.append(f"| {field} | {counts.get('original_value_verified', 0)} | {counts.get('original_value_differs', 0)} | {counts.get('unverified', 0)} |")
    lines += ["", "## 差异示例", "", "| 股票 | 报告期 | 字段 | PDF 值 | 当前缓存值 | 原件页码 |", "|---|---|---|---:|---:|---:|"]
    for row in frame.loc[frame.verification_status.eq("original_value_differs")].head(20).itertuples(index=False):
        lines.append(f"| {row.ticker} | {row.report_period.date()} | {row.field} | {row.original_value:.6g} | {row.current_vendor_value:.6g} | {row.page} |")
    lines += ["", "不同不一定意味着修订；金额单位、报表口径和 PDF 文本抽取都可能造成差异。所有差异保留原句和页码，等待逐项复核。",
              "三季报 ROE 的当季与年初至今列常交错，当前保守地不自动抽取。Q1/Q3 仅从明确标为元的合并报表抽取营业成本及资产负债表项目；半年报结构多样，此类字段暂不自动抽取。",
              f"核验范围只覆盖 {year} 年前三个报告期的上述字段；其他年份与字段仍按原有审计状态处理。", ""]
    (raw / f"quarterly_{year}_verification_report.md").write_text("\n".join(lines))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()
    print(json.dumps(verify(year=args.year), ensure_ascii=False))

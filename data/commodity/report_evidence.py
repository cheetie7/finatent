"""Extract short, traceable business passages from disclosed annual reports."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json

import pandas as pd
import requests
from pypdf import PdfReader

from data.historical.storage import write_parquet


HEADINGS = (
    "报告期内公司从事的主要业务", "报告期内公司从事的业务情况",
    "公司所从事的主要业务", "主要业务、主要产品或服务情况",
)


def collect_report_passages(root: Path) -> dict:
    review = pd.read_parquet(root / "business_review.parquet")
    raw = root / "raw" / "cninfo" / "annual_pdf"
    raw.mkdir(parents=True, exist_ok=True)
    records, status = [], {}
    for index, row in enumerate(review.itertuples(index=False), 1):
        if pd.isna(row.annual_report_url):
            status[row.ticker] = {"status": "no_report"}
            continue
        path = raw / f"{row.ticker}_{int(row.report_year)}.pdf"
        try:
            if path.exists():
                content = path.read_bytes()
            else:
                response = requests.get(row.annual_report_url,
                                        headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
                response.raise_for_status()
                content = response.content
                if len(content) > 80_000_000:
                    raise ValueError("PDF exceeds 80 MB download limit")
                if not content.startswith(b"%PDF-"):
                    raise ValueError("Response is not a PDF")
                path.write_bytes(content)
            pdf = PdfReader(BytesIO(content))
            passage, page_number, matched_heading = None, None, None
            is_summary = "年度报告摘要" in (pdf.pages[0].extract_text() or "")
            for page_index in range(5, min(len(pdf.pages), 100)) if not is_summary else ():
                text = pdf.pages[page_index].extract_text() or ""
                heading = next((phrase for phrase in HEADINGS if phrase in text), None)
                if heading:
                    pos = text.find(heading)
                    excerpt = text[pos:]
                    if len(excerpt) < 1800 and page_index + 1 < len(pdf.pages):
                        excerpt += "\n" + (pdf.pages[page_index + 1].extract_text() or "")
                    # A contents page names the section but has no business narrative.
                    if (len(excerpt) < 350 or "目录" in excerpt[:200]
                            or "报告期内核心竞争力分析" in excerpt[:120]):
                        continue
                    passage = " ".join(excerpt[:6000].split())
                    page_number, matched_heading = page_index + 1, heading
                    break
            if passage is None and not is_summary:
                for page_index in range(2, min(len(pdf.pages), 25)):
                    text = pdf.pages[page_index].extract_text() or ""
                    if "主要产品与服务项目" in text:
                        pos = text.index("主要产品与服务项目")
                        passage = " ".join(text[pos:pos + 1800].split())
                        page_number, matched_heading = page_index + 1, "主要产品与服务项目"
                        break
            if passage is None and not is_summary:
                for page_index in range(5, min(len(pdf.pages), 80)):
                    text = pdf.pages[page_index].extract_text() or ""
                    if "业务回顾" in text and "油气和新能源业务" in text:
                        pos = text.index("油气和新能源业务")
                        passage = " ".join(text[pos:pos + 6000].split())
                        page_number, matched_heading = page_index + 1, "油气和新能源业务"
                        break
            if passage is None and not is_summary:
                for page_index in range(5, min(len(pdf.pages), 80)):
                    text = pdf.pages[page_index].extract_text() or ""
                    heading = "公司主要从事" if "公司主要从事" in text else None
                    if heading:
                        pos = text.index(heading)
                        passage = " ".join(text[pos:pos + 6000].split())
                        page_number, matched_heading = page_index + 1, heading
                        break
            status[row.ticker] = {"status": "summary_pdf" if is_summary else "ok" if passage else "no_business_passage",
                                  "bytes": len(content), "pages": len(pdf.pages)}
            records.append({"ticker": row.ticker, "report_year": int(row.report_year),
                            "announcement_date": row.announcement_date,
                            "pdf_url": row.annual_report_url,
                            "pdf_sha256": sha256(content).hexdigest(),
                            "page_number": page_number, "matched_heading": matched_heading,
                            "passage": passage})
        except Exception as exc:
            status[row.ticker] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        if index % 20 == 0:
            print(f"annual PDFs checked: {index}/{len(review)}", flush=True)
    write_parquet(pd.DataFrame(records), root / "business_report_passages.parquet")
    (root / "business_report_source_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return {"stocks": len(status), "status": {key: sum(v["status"] == key for v in status.values())
                                              for key in sorted({v["status"] for v in status.values()})}}

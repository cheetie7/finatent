"""Extract dated business passages from cached 2019-2023 annual reports.

Extraction yields evidence for review, never an automatic confirmed commodity link.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from data.commodity.report_evidence import HEADINGS
from data.historical.storage import write_parquet


def extract(root: Path) -> dict:
    download = json.loads((root / "historical_report_download_status.json").read_text())
    rows = []
    for number, item in enumerate(download, 1):
        if item["status"] != "cached_pdf":
            rows.append({**item, "passage_status": "download_failed", "page_number": None,
                         "passage": None})
            continue
        try:
            path = Path(item["path"])
            if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Cached PDF changed")
            pdf = PdfReader(path)
            first = pdf.pages[0].extract_text() or ""
            if "年度报告摘要" in first:
                rows.append({**item, "passage_status": "summary_pdf", "page_number": None,
                             "passage": None})
                continue
            found = None
            for page_number in range(5, min(len(pdf.pages), 100)):
                try:
                    text = pdf.pages[page_number].extract_text() or ""
                except Exception:
                    continue
                heading = next((word for word in HEADINGS if word in text), None)
                if heading is None:
                    continue
                passage = text[text.index(heading):]
                if len(passage) < 1500 and page_number + 1 < len(pdf.pages):
                    passage += "\n" + (pdf.pages[page_number + 1].extract_text() or "")
                if len(passage) < 350 or "目录" in passage[:200]:
                    continue
                found = (page_number + 1, " ".join(passage[:6000].split()))
                break
            if found is None:
                for page_number in range(5, min(len(pdf.pages), 100)):
                    try:
                        text = pdf.pages[page_number].extract_text() or ""
                    except Exception:
                        continue
                    heading = next((word for word in ("勘探与生产业务", "油气和新能源业务", "煤炭业务", "公司主要从事") if word in text), None)
                    if heading is None or len(text) < 500 or "目录" in text[:200]:
                        continue
                    found = (page_number + 1, " ".join(text[text.index(heading):text.index(heading) + 6000].split()))
                    break
            rows.append({**item, "passage_status": "ok" if found else "no_business_passage",
                         "page_number": found[0] if found else None,
                         "passage": found[1] if found else None})
        except Exception as exc:
            rows.append({**item, "passage_status": "failed", "page_number": None,
                         "passage": None, "reason": f"{type(exc).__name__}: {exc}"})
        if number % 20 == 0:
            print(f"passages {number}/{len(download)}", flush=True)
    frame = pd.DataFrame(rows)
    write_parquet(frame, root / "historical_business_passages.parquet")
    return {"reports": len(frame), "statuses": frame.passage_status.value_counts().to_dict()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/commodity"))
    args = parser.parse_args()
    print(json.dumps(extract(args.root), ensure_ascii=False))

"""Read the public BSE old/new stock-code table without private endpoints."""
from datetime import date, datetime, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json

import pandas as pd
import requests

from data.historical.storage import write_parquet


def fetch_code_mapping(root: Path, url: str, switch_date: str) -> pd.DataFrame:
    response = requests.get(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 Chrome/130.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }, timeout=30)
    response.raise_for_status()
    html = response.content.decode("utf-8")
    tables = pd.read_html(StringIO(html), header=None)
    table = next((frame for frame in tables if len(frame.columns) == 5 and
                  frame.iloc[0].astype(str).tolist() == ["序号", "证券简称", "上市日期", "旧代码", "新代码"]), None)
    if table is None:
        raise ValueError("BSE code mapping table or expected headers not found")
    frame = table.iloc[1:].copy()
    frame.columns = ["ordinal", "name", "source_list_date", "old_code", "new_code"]
    frame = frame.loc[frame.old_code.astype(str).str.fullmatch(r"\d{6}") &
                      frame.new_code.astype(str).str.fullmatch(r"\d{6}")].copy()
    frame["source_list_date"] = pd.to_datetime(frame.source_list_date, errors="raise").dt.date
    if frame.empty or frame.old_code.duplicated().any() or frame.new_code.duplicated().any():
        raise ValueError("BSE code mapping empty or contains duplicate codes")
    frame["list_date"] = frame.source_list_date.map(lambda value: max(value, date(2021, 11, 15)))
    frame["ticker"] = frame.new_code.astype(str) + ".BJ"
    frame["historical_ticker"] = frame.old_code.astype(str) + ".BJ"
    frame["code_switch_date"] = date.fromisoformat(switch_date)
    frame["source_ref"] = url
    source = root / "raw" / "bse" / "code_mapping.html"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(response.content)
    write_parquet(frame, root / "bse_code_mapping.parquet")
    (source.parent / "manifest.json").write_text(json.dumps({
        "url": url, "fetched_at": datetime.now(timezone.utc).isoformat(),
        "bytes": len(response.content), "sha256": sha256(response.content).hexdigest(),
        "rows": len(frame),
    }, ensure_ascii=False, indent=2))
    return frame

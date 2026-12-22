"""Probe official exchange daily reports in small, resumable month batches."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from akshare.futures import futures_daily_bar
import requests
import yaml


ENDPOINTS = {
    "SHFE": "https://www.shfe.com.cn/data/tradedata/future/dailydata/kx{date}.dat",
    "INE": "https://www.ine.cn/data/tradedata/future/dailydata/kx{date}.dat",
    "DCE": "https://www.dce.com.cn/dcereport/publicweb/dailystat/dayQuotes",
}


def probe(market, year, month, output=Path("data/commodity/issue_resolution/raw_official"), max_days=None):
    market = market.upper()
    days = [day for day in futures_daily_bar.calendar if day.startswith(f"{year:04d}{month:02d}")]
    if max_days is not None:
        days = days[:max_days]
    folder = Path(output) / market.lower()
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for day in days:
        body_path = folder / f"{day}.body"
        meta_path = folder / f"{day}.json"
        if meta_path.exists():
            results.append(json.loads(meta_path.read_text()))
            continue
        url = ENDPOINTS[market].format(date=day)
        payload = {"contractId": "", "lang": "zh", "optionSeries": "", "statisticsType": "0",
                   "tradeDate": day, "tradeType": "1", "varietyId": "jm"}
        record = {"market": market, "trade_date": day, "url": url,
                  "method": "POST" if market == "DCE" else "GET", "request_payload": payload if market == "DCE" else None,
                  "source_claim": "official_domain_response_unverified_content"}
        for attempt in range(2):
            try:
                response = (requests.post(url, json=payload, timeout=8) if market == "DCE" else
                            requests.get(url, timeout=8))
                body_path.write_bytes(response.content)
                record.update({"http_status": response.status_code, "content_type": response.headers.get("content-type"),
                               "bytes": len(response.content), "sha256": hashlib.sha256(response.content).hexdigest(),
                               "body_file": str(body_path)})
                try:
                    parsed = response.json()
                    record["json_type"] = type(parsed).__name__
                    record["json_keys"] = list(parsed)[:12] if isinstance(parsed, dict) else None
                    record["has_contract_rows"] = bool(parsed.get("o_curinstrument") or parsed.get("data")) if isinstance(parsed, dict) else False
                except ValueError:
                    record["has_contract_rows"] = False
                break
            except requests.RequestException as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                if attempt == 0:
                    time.sleep(1)
        meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        results.append(record)
        time.sleep(0.15)
    return {"market": market, "year": year, "month": month, "requested": len(days),
            "http_200_with_rows": sum(r.get("http_status") == 200 and r.get("has_contract_rows") for r in results),
            "http_errors": sum(r.get("http_status") not in (None, 200) for r in results),
            "network_errors": sum("error" in r and "http_status" not in r for r in results)}


def probe_parameters(market, year, month, root=Path("data/commodity/issue_resolution")):
    market = market.upper()
    if market not in ("SHFE", "INE"):
        raise ValueError("Official parameter file only verified for SHFE and INE")
    days = [day for day in futures_daily_bar.calendar if day.startswith(f"{year:04d}{month:02d}")]
    if not days:
        return {"market": market, "year": year, "month": month, "status": "no_trading_day"}
    day = days[0]
    folder = Path(root) / "raw_official_params" / market.lower()
    folder.mkdir(parents=True, exist_ok=True)
    body_path, meta_path = folder / f"{day}.body", folder / f"{day}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    url = f"https://www.{market.lower()}.cn/data/busiparamdata/future/ContractBaseInfo{day}.dat"
    record = {"market": market, "trade_date": day, "url": url, "source_claim": "official_domain_contract_parameters"}
    try:
        response = requests.get(url, timeout=10)
        body_path.write_bytes(response.content)
        record.update({"http_status": response.status_code, "bytes": len(response.content),
                       "sha256": hashlib.sha256(response.content).hexdigest(), "body_file": str(body_path)})
        try:
            parsed = response.json()
            record["contract_rows"] = len(parsed.get("ContractBaseInfo", []))
        except ValueError:
            record["contract_rows"] = 0
    except requests.RequestException as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    time.sleep(0.15)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", required=True, choices=ENDPOINTS)
    parser.add_argument("--year", type=int)
    parser.add_argument("--month", type=int)
    parser.add_argument("--max-days", type=int)
    parser.add_argument("--kind", choices=("daily", "parameters"), default="daily")
    parser.add_argument("--all-months", action="store_true")
    args = parser.parse_args()
    if args.all_months:
        config = yaml.safe_load(Path("config/commodity.yaml").read_text())
        first = tuple(map(int, config["fetch_start"].split("-")[:2]))
        last = tuple(map(int, config["end"].split("-")[:2]))
        months = [(year, month) for year in range(first[0], last[0] + 1) for month in range(1, 13)
                  if first <= (year, month) <= last]
    elif args.year and args.month:
        months = [(args.year, args.month)]
    else:
        parser.error("provide --all-months or both --year and --month")
    for year, month in months:
        result = (probe_parameters(args.market, year, month) if args.kind == "parameters" else
                  probe(args.market, year, month, max_days=args.max_days))
        print(json.dumps(result), flush=True)

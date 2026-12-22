"""Run with python -m data.commodity {prices,stocks,quality}."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import yaml

from data.historical.normalize import dates, tickers
from data.historical.providers import AKShare, BaoStock, Request
from data.historical.storage import Cache, write_parquet
from data.commodity.bse import fetch_code_mapping
from data.commodity.business import collect_segments, review_candidates
from data.commodity.disclosures import collect_annual_index
from data.commodity.report_evidence import collect_report_passages
from data.commodity.screening import screen_reports
from data.commodity.pool import build_pool
from data.commodity.extraction_audit import audit_extraction
from data.commodity.thermal_coal_public import crawl_public_quotes


def config(path):
    settings = yaml.safe_load(Path(path).read_text())
    return settings, Path(settings["data_dir"])


def fetch_sw(settings, root):
    """Keep verified original files; never cache an error page as an XLS."""
    import requests

    source_dir = root / "raw" / "swsresearch"
    source_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for key, filename in (("sw_codes_url", "SwClassCode_2021.xls"),
                          ("sw_events_url", "StockClassifyUse_stock.xls")):
        path = source_dir / filename
        if not path.exists():
            response = requests.get(settings[key], timeout=45)
            response.raise_for_status()
            content = response.content
            if not content.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
                raise ValueError(f"Official response is not an XLS: {settings[key]}")
            path.write_bytes(content)
        content = path.read_bytes()
        if not content.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
            raise ValueError(f"Cached official file is not an XLS: {path}")
        result[filename] = {"path": str(path), "bytes": len(content),
                            "sha256": sha256(content).hexdigest(), "url": settings[key]}
    for filename in ("2014to2021.xlsx", "SwClass.rar", "StockClassifyUse_stock_2021_archive.xls"):
        path = source_dir / filename
        if path.exists():
            content = path.read_bytes()
            result[filename] = {"path": str(path), "bytes": len(content),
                                "sha256": sha256(content).hexdigest(), "source": "user_supplied"}
    (source_dir / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def sw_dictionary(settings, root, source_files):
    """Build a dated target-code dictionary from the supplied official workbooks."""
    new = pd.read_excel(source_files["SwClassCode_2021.xls"]["path"], dtype="string")
    old_path = root / "raw" / "swsresearch" / "2014to2021.xlsx"
    old = pd.read_excel(old_path, sheet_name="新旧对比版本2", header=1, dtype="string")
    records = []
    for group, rule in settings["industries"].items():
        for version, table, code_field, name_field, start, end in (
            ("2014", old, "行业代码", "旧版三级行业", "2014-02-21", "2021-07-30"),
            ("2021", new, "行业代码", "三级行业名称", "2021-07-30", None),
        ):
            for code in map(str, rule[f"sw_{version}"]):
                found = table.loc[table[code_field].eq(code), name_field].dropna().unique()
                if len(found) != 1:
                    raise ValueError(f"SW {version} code {code}: expected one official name, got {list(found)}")
                records.append({"industry_code": code, "industry_name": group,
                                "sw_industry_name": str(found[0]), "industry_level": "3",
                                "valid_from": start, "valid_to": end,
                                "source_ref": f"SW{version}/{old_path.name if version == '2014' else 'SwClassCode_2021.xls'}"})
    frame = pd.DataFrame(records)
    write_parquet(frame, root / "sw_target_dictionary.parquet")
    return frame


def prices(settings, root):
    cache = Cache(root / "raw")
    ak = AKShare()
    status = {}
    records = []
    for name, item in settings["commodities"].items():
        records.append({"commodity": name, **item})
        if item["source"] == "unavailable":
            status[name] = {"status": "unavailable", "reason": item["reason"]}
            continue
        try:
            if item["source"] == "akshare_futures_main_sina":
                raw = cache.load(ak, Request("commodity_daily", "futures_main_sina", {
                    "symbol": item["code"],
                    "start_date": settings["fetch_start"].replace("-", ""),
                    "end_date": settings["end"].replace("-", ""),
                }))
                day = next((c for c in ("日期", "date", "Date") if c in raw), None)
                close = next((c for c in ("收盘价", "收盘", "close", "Close") if c in raw), None)
                if not day or not close:
                    raise ValueError(f"Unknown source fields: {list(raw.columns)}")
                frame = pd.DataFrame({"trade_date": dates(raw[day]),
                                      "raw_price": pd.to_numeric(raw[close], errors="coerce")})
            elif item["source"] in ("eia_brent_csv", "eia_henry_hub_xls"):
                # EIA publishes this daily series as a direct CSV; keep the downloaded bytes as evidence.
                import requests
                url = ("https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"
                       if item["source"] == "eia_henry_hub_xls" else
                       "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls")
                source = root / "raw" / "eia" / url.rsplit("/", 1)[-1]
                source.parent.mkdir(parents=True, exist_ok=True)
                if not source.exists():
                    response = requests.get(url, timeout=30)
                    response.raise_for_status()
                    source.write_bytes(response.content)
                raw = pd.read_excel(source, sheet_name=1, skiprows=2)
                frame = pd.DataFrame({"trade_date": dates(raw.iloc[:, 0]),
                                      "raw_price": pd.to_numeric(raw.iloc[:, 1], errors="coerce")})
            else:
                raise ValueError(f"Unsupported source: {item['source']}")
            frame = frame.loc[frame.trade_date.between(pd.Timestamp(settings["fetch_start"]).date(),
                                                       pd.Timestamp(settings["end"]).date())].copy()
            frame["commodity"] = name
            frame["source"] = item["source"]
            frame["source_code"] = item["code"]
            frame["available_from"] = frame["trade_date"]  # publication lag unverified
            duplicate_dates = int(frame.trade_date.duplicated().sum())
            if duplicate_dates:
                raise ValueError(f"{duplicate_dates} duplicate source dates")
            write_parquet(frame.sort_values("trade_date"), root / "prices" / f"{name}.parquet")
            official = frame.loc[frame.trade_date.ge(pd.Timestamp(settings["start"]).date())]
            status[name] = {"status": "ok", "rows": len(official),
                            "first": str(official.trade_date.min()), "last": str(official.trade_date.max()),
                            "null_prices": int(official.raw_price.isna().sum()),
                            "nonpositive_prices": int(official.raw_price.le(0).sum()),
                            "duplicate_dates": duplicate_dates}
        except Exception as exc:
            status[name] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    write_parquet(pd.DataFrame(records), root / "commodity_universe.parquet")
    (root / "source_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return status


def stocks(settings, root):
    source_files = fetch_sw(settings, root)
    dictionary = sw_dictionary(settings, root, source_files)
    dictionary["valid_from"] = dates(dictionary.valid_from)
    dictionary["valid_to"] = dates(dictionary.valid_to)
    cache = Cache(root / "raw")
    bao = BaoStock()
    try:
        raw = cache.load(bao, Request("all_a_share_lifecycle", "query_stock_basic"))
    finally:
        bao.close()
    equity = raw.loc[raw.type.eq("1")].copy()
    equity["ticker"] = tickers(equity.code)
    equity["list_date"] = dates(equity.ipoDate)
    equity["delist_date"] = dates(equity.outDate)
    equity["lifecycle_source"] = "BaoStock/query_stock_basic"
    equity["delist_status_verified"] = equity.status.eq("1") | equity.delist_date.notna()
    equity = equity.loc[equity.list_date.le(pd.Timestamp(settings["end"]).date()) &
                        (equity.delist_date.isna() | equity.delist_date.ge(pd.Timestamp(settings["start"]).date()))]
    bse_path = root / "bse_code_mapping.parquet"
    if bse_path.exists():
        bj = pd.read_parquet(bse_path)
        bj_rows = pd.DataFrame({"ticker": bj.ticker, "code_name": bj.name,
                                "list_date": dates(bj.list_date),
                                "delist_date": dates(pd.Series([None] * len(bj))),
                                "lifecycle_source": "BSE/code_mapping",
                                "delist_status_verified": False})
        equity = pd.concat([equity, bj_rows], ignore_index=True)
    events = pd.read_excel(source_files["StockClassifyUse_stock.xls"]["path"], dtype="string")
    events = events.rename(columns={"股票代码": "symbol", "计入日期": "start_date", "行业代码": "industry_code", "更新日期": "update_time"})
    symbols = events.symbol.astype("string").str.strip().str.zfill(6)
    suffix = symbols.str[0].map({"0": ".SZ", "3": ".SZ", "6": ".SH",
                                 "4": ".BJ", "8": ".BJ", "9": ".BJ"})
    events["ticker"] = tickers(symbols + suffix)
    events["valid_from"] = dates(events.start_date)
    events = events.sort_values(["ticker", "valid_from"]).drop_duplicates(["ticker", "valid_from"], keep="last")
    events["valid_to"] = events.groupby("ticker").valid_from.shift(-1)
    archive_path = root / "raw" / "swsresearch" / "最新个股申万行业分类(完整版-截至7月末).xlsx"
    archive = pd.read_excel(archive_path, dtype={"股票代码": "string", "行业代码": "string"})
    archive = archive.loc[archive["交易所"].eq("A股"), ["股票代码", "行业代码"]].copy()
    archive["ticker"] = tickers(archive["股票代码"].str[:6] + archive["股票代码"].str[-3:])
    archive_pairs = set(zip(archive.ticker, archive["行业代码"]))
    matches = events.merge(dictionary, on="industry_code", suffixes=("_event", "_dictionary"))
    matches["matched_from"] = matches[["valid_from_event", "valid_from_dictionary"]].max(axis=1)
    matches["matched_to"] = matches[["valid_to_event", "valid_to_dictionary"]].min(axis=1)
    matches = matches.loc[matches.matched_to.isna() | matches.matched_from.lt(matches.matched_to)].copy()
    switch = pd.Timestamp("2021-07-30").date()
    crosses_switch = matches.valid_from_event.lt(switch) & matches.matched_from.ge(switch)
    confirmed = pd.Series(list(zip(matches.ticker, matches.industry_code)), index=matches.index).isin(archive_pairs)
    matches = matches.loc[~crosses_switch | confirmed].copy()
    matches = matches.loc[matches.industry_name.isin(settings["industries"]) & matches.industry_level.isin(["2", "3", "L2", "L3"])]
    stock = equity[["ticker", "code_name", "list_date", "delist_date",
                    "lifecycle_source", "delist_status_verified"]].rename(columns={"code_name": "name"})
    stock = stock.merge(matches[["ticker", "industry_code", "industry_name", "sw_industry_name", "industry_level", "matched_from", "matched_to", "source_ref"]], on="ticker", how="inner")
    stock = stock.rename(columns={"matched_from": "valid_from", "matched_to": "valid_to"})
    stock["valid_from"] = stock[["valid_from", "list_date"]].max(axis=1)
    stock["valid_to"] = stock[["valid_to", "delist_date"]].min(axis=1)
    sample_start = pd.Timestamp(settings["start"]).date()
    sample_end = pd.Timestamp(settings["end"]).date()
    stock = stock.loc[stock.valid_from.le(sample_end) &
                      (stock.valid_to.isna() | stock.valid_to.gt(sample_start))].copy()
    stock["valid_from"] = stock.valid_from.where(stock.valid_from.ge(sample_start), sample_start)
    after_end = (pd.Timestamp(settings["end"]) + pd.Timedelta(days=1)).date()
    stock["valid_to"] = stock.valid_to.where(stock.valid_to.notna() & stock.valid_to.le(after_end), after_end)
    if bse_path.exists():
        stock = stock.merge(bj[["ticker", "historical_ticker", "code_switch_date"]],
                            on="ticker", how="left", validate="many_to_one")
    mapping = []
    for row in stock.itertuples(index=False):
        rule = settings["industries"][row.industry_name]
        verified = settings.get("verified_business", {}).get(row.ticker)
        commodities = (verified["commodities"] if verified else
                       rule.get("commodity_by_sw_code", {}).get(row.industry_code, rule["commodities"]))
        for commodity in commodities:
            mapping.append({"ticker": row.ticker, "commodity": commodity,
                            "chain_position": verified["position"] if verified else rule["position"],
                            "relation_type": verified["relation_type"] if verified else "industry_candidate",
                            "evidence": verified["evidence"] if verified else
                                        f"SW {row.industry_code}: {row.source_ref}; company business unverified",
                            "valid_from": max(row.valid_from, pd.Timestamp(verified["valid_from"]).date()) if verified else row.valid_from,
                            "valid_to": row.valid_to, "revenue_share": None,
                            "business_confirmed": bool(verified),
                            "resource_producer": False if verified and verified["position"] == "processing" else None})
    write_parquet(stock, root / "stock_universe.parquet")
    write_parquet(pd.DataFrame(mapping), root / "commodity_stock_mapping.parquet")
    return len(stock), len(mapping)


def quality(settings, root):
    status = json.loads((root / "source_status.json").read_text()) if (root / "source_status.json").exists() else {}
    result = {"source_status": status, "commodity_coverage": {}, "incomplete_commodities": [],
              "industry_stock_counts": {},
              "annual_stock_counts": {}, "commodity_stock_counts": {}, "unconfirmed_stocks": [],
              "excluded_bj_candidates": [], "bse_source_status": "not_fetched"}
    bse_manifest = root / "raw" / "bse" / "manifest.json"
    if bse_manifest.exists():
        result["bse_source_status"] = json.loads(bse_manifest.read_text())
    for name in settings["commodities"]:
        path = root / "prices" / f"{name}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            frame = frame.loc[frame.trade_date.between(pd.Timestamp(settings["start"]).date(), pd.Timestamp(settings["end"]).date())]
            result["commodity_coverage"][name] = {"first": str(frame.trade_date.min()), "last": str(frame.trade_date.max()),
                "trading_days": int(frame.trade_date.nunique()), "null_prices": int(frame.raw_price.isna().sum()),
                "duplicate_dates": int(frame.trade_date.duplicated().sum()), "nonpositive_prices": int(frame.raw_price.le(0).sum())}
            # Calendar endpoints may be weekends or holidays; flag only material edge gaps.
            if (frame.empty or frame.trade_date.min() > (pd.Timestamp(settings["start"]) + pd.Timedelta(days=7)).date()
                    or frame.trade_date.max() < (pd.Timestamp(settings["end"]) - pd.Timedelta(days=7)).date()):
                result["incomplete_commodities"].append(name)
        else:
            result["incomplete_commodities"].append(name)
    path = root / "stock_universe.parquet"
    if path.exists():
        stock = pd.read_parquet(path)
        result["industry_stock_counts"] = stock.groupby("industry_name").ticker.nunique().to_dict()
        for year in range(pd.Timestamp(settings["start"]).year, pd.Timestamp(settings["end"]).year + 1):
            result["annual_stock_counts"][str(year)] = int(stock.loc[
                pd.to_datetime(stock.valid_from).le(pd.Timestamp(f"{year}-12-31")) &
                (stock.valid_to.isna() | pd.to_datetime(stock.valid_to).ge(pd.Timestamp(f"{year}-01-01")))].ticker.nunique())
    path = root / "commodity_stock_mapping.parquet"
    if path.exists():
        mapping = pd.read_parquet(path)
        result["commodity_stock_counts"] = mapping.groupby("commodity").ticker.nunique().to_dict()
        result["unconfirmed_stocks"] = sorted(mapping.loc[~mapping.business_confirmed, "ticker"].unique().tolist())
        result["confirmed_business_mapping_rows"] = int(mapping.business_confirmed.sum())
    for name in ("business_source_status", "annual_report_source_status", "business_report_source_status"):
        path = root / f"{name}.json"
        if path.exists():
            values = json.loads(path.read_text())
            result[name] = {status: sum(item["status"] == status for item in values.values())
                            for status in sorted({item["status"] for item in values.values()})}
    path = root / "business_review.parquet"
    if path.exists():
        review = pd.read_parquet(path)
        result["business_review_status"] = review.status.value_counts().to_dict()
        result["business_position_hints"] = review.position_hint.value_counts().to_dict()
    path = root / "business_screening_2024.parquet"
    if path.exists():
        screening = pd.read_parquet(path)
        result["business_screening_2024"] = screening.position_2024.fillna("unresolved").value_counts().to_dict()
    path = root / "stock_pool.parquet"
    if path.exists():
        pool = pd.read_parquet(path)
        result["verified_stock_pool"] = {"stocks": int(pool.ticker.nunique()),
                                         "first_valid_from": str(pool.valid_from.min()),
                                         "last_valid_from": str(pool.valid_from.max()),
                                         "annual_counts": {str(year): int(pool.loc[
                                             (pd.to_datetime(pool.valid_from) <= pd.Timestamp(f"{year}-12-31")) &
                                             (pd.to_datetime(pool.valid_to) > pd.Timestamp(f"{year}-01-01"))
                                         ].ticker.nunique()) for year in range(
                                             pd.Timestamp(settings["start"]).year,
                                             pd.Timestamp(settings["end"]).year + 1)}}
    path = root / "extraction_audit_2024.parquet"
    if path.exists():
        audit = pd.read_parquet(path)
        result["extraction_audit_2024"] = audit.audit_status.value_counts().to_dict()
    path = root / "thermal_coal_public_status.json"
    if path.exists():
        audit = json.loads(path.read_text())
        result["thermal_coal_public_probe"] = {key: audit[key] for key in
                                                ("status", "records", "pages_checked", "stopped", "first", "last")}
    sw_events = root / "raw" / "swsresearch" / "StockClassifyUse_stock.xls"
    if sw_events.exists():
        events = pd.read_excel(sw_events, dtype={"股票代码": "string", "行业代码": "string"})
        target_codes = {str(code) for rule in settings["industries"].values()
                        for version in ("sw_2014", "sw_2021") for code in rule[version]}
        bj = events.loc[events["行业代码"].isin(target_codes), "股票代码"].str.zfill(6)
        candidates = set((bj.loc[bj.str[0].isin(["4", "8", "9"])] + ".BJ").unique().tolist())
        included = set(pd.read_parquet(root / "stock_universe.parquet").ticker) if (root / "stock_universe.parquet").exists() else set()
        result["excluded_bj_candidates"] = sorted(candidates - included)
    root.mkdir(parents=True, exist_ok=True)
    (root / "quality.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prices", "sw-fetch", "bse-fetch", "stocks", "business", "disclosures", "disclosures-cache", "business-review", "report-passages", "screen-2024", "pool", "audit-2024", "thermal-public", "quality", "all"])
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--max-pages", type=int, default=5)
    args = parser.parse_args()
    settings, root = config(args.config)
    if args.action in ("prices", "all"):
        print(json.dumps(prices(settings, root), ensure_ascii=False, indent=2))
    if args.action == "sw-fetch":
        print(json.dumps(fetch_sw(settings, root), ensure_ascii=False, indent=2))
    if args.action == "bse-fetch":
        frame = fetch_code_mapping(root, settings["bse_code_mapping_url"],
                                   settings["bse_code_switch_date"])
        print(f"BSE code mapping: {len(frame)} rows")
    if args.action in ("stocks", "all"):
        print(stocks(settings, root))
    if args.action == "business":
        print(json.dumps(collect_segments(settings, root), ensure_ascii=False, indent=2))
    if args.action == "disclosures":
        print(json.dumps(collect_annual_index(root), ensure_ascii=False, indent=2))
    if args.action == "disclosures-cache":
        print(json.dumps(collect_annual_index(root, use_cache=True), ensure_ascii=False, indent=2))
    if args.action == "business-review":
        print(json.dumps(review_candidates(settings, root), ensure_ascii=False, indent=2))
    if args.action == "report-passages":
        print(json.dumps(collect_report_passages(root), ensure_ascii=False, indent=2))
    if args.action == "screen-2024":
        print(json.dumps(screen_reports(root), ensure_ascii=False, indent=2))
    if args.action == "pool":
        print(json.dumps(build_pool(settings, root), ensure_ascii=False, indent=2))
    if args.action == "audit-2024":
        print(json.dumps(audit_extraction(root), ensure_ascii=False, indent=2))
    if args.action == "thermal-public":
        print(json.dumps(crawl_public_quotes(root, settings["start"], settings["end"],
                                             max_pages=args.max_pages), ensure_ascii=False, indent=2))
    if args.action in ("quality", "all"):
        print(json.dumps(quality(settings, root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

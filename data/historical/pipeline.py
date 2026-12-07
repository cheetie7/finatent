from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

from data.historical import normalize as n
from data.historical.providers import (
    AKShare, BaoStock, EvidenceFiles, OpenConstituents, Request, TemporarySourceError,
)
from data.historical.storage import Cache, write_parquet


INDEX_ENDPOINTS = {"000300": "query_hs300_stocks", "000905": "query_zz500_stocks"}
OPEN_ROOT = "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history"
SW_FILE = "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls"
SOURCE_ERRORS = (ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError,
                 TemporarySourceError)


class Pipeline:
    def __init__(self, root: Path, warmup: bool):
        self.raw = Cache(root / "raw")
        self.output = root / "normalized" / ("pilot_2019_2025" if warmup else "pilot_2020_2025")
        self.start = date(2019, 1, 1) if warmup else n.START
        self.report = {"status": "incomplete", "tables": {}, "issues": [],
                       "dataset_start": str(n.START), "dataset_end": str(n.END),
                       "fetch_start": str(self.start), "pool_date": str(n.ANCHOR)}
        self.bao = BaoStock()
        self.ak = AKShare()
        self.files = EvidenceFiles()

    def attempt(self, label: str, action: Callable):
        try:
            return action()
        except SOURCE_ERRORS as exc:
            self.report["issues"].append({"step": label, "error": str(exc)})
            return None

    def save(self, name, frame, keys, date_columns=()):
        stats = {"input_rows": len(frame),
                 "exact_duplicates": int(frame.duplicated().sum())}
        frame = frame.drop_duplicates()
        conflicts = frame.duplicated(keys, keep=False)
        stats.update({
            "conflicting_rows": int(conflicts.sum()),
            "null_keys": {key: int(frame[key].isna().sum()) for key in keys},
            "nulls": {key: int(count) for key, count in frame.isna().sum().items()},
            "ranges": {col: {"first": str(frame[col].dropna().min()), "last": str(frame[col].dropna().max())}
                       if frame[col].notna().any() else {"first": None, "last": None}
                       for col in date_columns},
        })
        self.report["tables"][name] = stats
        if conflicts.any() or any(stats["null_keys"].values()):
            raise ValueError(f"{name}: conflicting or missing business keys")
        for col in date_columns:
            frame = frame.assign(**{col: frame[col].astype("date32[pyarrow]")})
        write_parquet(frame, self.output / f"{name}.parquet")
        stats["rows"] = len(frame)

    def local(self, dataset, path):
        return self.raw.load(self.files, self.files.request(dataset, path))

    def audit_open(self, trusted=None):
        tables = {}
        for name in ("csi300", "csi500"):
            raw = self.raw.load(OpenConstituents(), Request(
                name, "read_csv", {"url": f"{OPEN_ROOT}/{name}.csv"},
            ))
            start, end = n.dates(raw["opt-in"]), n.dates(raw["opt-out"])
            tables[name] = set(n.tickers(raw.loc[start.le(n.ANCHOR) &
                                                 (end.isna() | end.gt(n.ANCHOR)), "symbol"]))
        a, b = tables.values()
        result = {"csi300": len(a), "csi500": len(b), "overlap": len(a & b),
                  "union": len(a | b)}
        if trusted is not None:
            result["symmetric_difference_vs_baseline"] = {
                name: len(tables[name] ^ set(trusted.loc[trusted.index_code.eq(code), "ticker"]))
                for code, name in zip(INDEX_ENDPOINTS, tables)
            }
        self.report["open_constituents_audit"] = result

    def universe(self, baseline):
        if baseline:
            snapshots = self.local("baseline", baseline)
        else:
            pieces = []
            for code, endpoint in INDEX_ENDPOINTS.items():
                raw = self.raw.load(self.bao, Request(
                    "index_snapshot", endpoint, {"date": str(n.ANCHOR)},
                ))
                updated = n.dates(raw["updateDate"])
                if updated.nunique() != 1 or not updated.between(date(2019, 12, 27), n.ANCHOR).all():
                    raise ValueError(f"{code}: historical update date does not match the baseline week")
                pieces.append(pd.DataFrame({
                    "ticker": raw["code"], "index_code": code, "snapshot_date": n.ANCHOR,
                    "source_update_date": updated, "source_ref": f"BaoStock/{endpoint}",
                }))
            snapshots = pd.concat(pieces, ignore_index=True)
        securities = self.raw.load(self.bao, Request("security_lifecycle", "query_stock_basic"))
        members, lifecycle = n.base_universe(snapshots, securities)
        snapshot_dates = ["snapshot_date"]
        if "source_update_date" in members:
            snapshot_dates.append("source_update_date")
        self.save("index_baseline_members", members, ["snapshot_date", "ticker"], snapshot_dates)
        self.save("security_lifecycle", lifecycle, ["ticker"],
                  [*snapshot_dates, "list_date", "delist_date"])
        self.report["universe"] = {
            "baseline": len(members), "continuous_listings": int(lifecycle.eligible.sum()),
            "unknown_lifecycle": int(lifecycle.lifecycle_known.ne(True).fillna(True).sum()),
        }
        return members, lifecycle

    def calendar(self):
        raw = self.raw.load(self.bao, Request("trading_calendar", "query_trade_dates", {
            "start_date": str(self.start), "end_date": str(n.END),
        }))
        frame = pd.DataFrame({"trade_date": n.dates(raw["calendar_date"]),
                              "is_open": raw["is_trading_day"].map({"1": True, "0": False})})
        if (frame["is_open"].isna().any()
                or set(frame["trade_date"]) != set(pd.date_range(self.start, n.END).date)
                or frame.loc[frame["is_open"] & frame["trade_date"].ge(n.START), "trade_date"].min() != n.ANCHOR):
            raise ValueError("Incomplete BaoStock trading calendar")
        self.save("trading_calendar", frame, ["trade_date"], ["trade_date"])
        return sorted(frame.loc[frame["is_open"], "trade_date"].unique())

    def classifications(self, events_path, mapping_path, archive_path):
        if events_path:
            events = self.local("sw_classification_events", events_path)
            if events_path.suffix.lower() == ".xls":
                events = events.rename(columns={
                    "股票代码": "symbol", "计入日期": "start_date",
                    "行业代码": "industry_code", "更新日期": "update_time",
                }).assign(source_ref=SW_FILE)
        else:
            events = self.raw.load(self.ak, Request(
                "sw_classification_events", "stock_industry_clf_hist_sw",
            )).assign(source_ref=SW_FILE)
        if not mapping_path:
            raise ValueError("Supply --sw-mapping with the verified, versioned SW code dictionary")
        if archive_path:
            events = n.add_sw2021_archive(events, self.local("sw_2021_archive", archive_path))
        return n.industry_intervals(events, self.local("sw_dictionary", mapping_path))

    def industry_bar(self, code, units, calendar):
        raw = self.raw.load(self.ak, Request(
            "sw_index_daily_bar", "index_hist_sw", {"symbol": code, "period": "day"},
        ))
        frame = raw.rename(columns={"日期": "trade_date", "开盘": "open", "最高": "high",
                                    "最低": "low", "收盘": "close", "成交量": "source_volume",
                                    "成交额": "source_amount"}).copy()
        frame["trade_date"] = n.dates(frame["trade_date"])
        frame = frame.loc[frame["trade_date"].between(self.start, n.END)].copy()
        frame["index_code"] = f"{code}.SI"
        frame["series_version"] = "vendor_history_unverified"
        for col in ("open", "high", "low", "close", "source_volume", "source_amount"):
            frame[col] = n.numbers(frame[col])
        unit = units.loc[units["index_code"].eq(code)]
        if len(unit) > 1:
            raise ValueError(f"{code}: multiple unit definitions")
        for field, multiplier, target in (
            ("source_volume", "volume_multiplier", "volume_shares"),
            ("source_amount", "amount_multiplier", "amount_cny"),
        ):
            factor = unit.iloc[0][multiplier] if not unit.empty else ""
            if factor:
                frame[target] = frame[field] * float(factor)
            else:
                self.report["issues"].append({
                    "step": f"sw_units/{code}", "error": f"Unverified {target} unit",
                })
                frame[target] = pd.Series(pd.NA, index=frame.index, dtype="Float64")
        columns = ["index_code", "series_version", "trade_date", "open", "high", "low",
                   "close", "volume_shares", "amount_cny"]
        if calendar is not None:
            self.coverage(f"sw/{code}", calendar, frame["trade_date"])
        return frame[columns]

    def coverage(self, label, expected, actual):
        expected, actual = set(expected), set(actual)
        self.report.setdefault("coverage", {})[label] = {
            "expected": len(expected), "observed": len(actual),
            "missing": sorted(map(str, expected - actual)),
            "unexpected": sorted(map(str, actual - expected)),
        }

    def stocks(self, sample, calendar, verified):
        bars, valuations = [], []
        financials = defaultdict(list)
        periods = pd.period_range(self.start, n.END, freq="Q")
        for ticker in sample["ticker"]:
            code, exchange = ticker.split(".")
            symbol = f"{exchange.lower()}.{code}"
            def daily():
                raw = self.raw.load(self.bao, Request("stock_daily", "query_history_k_data_plus", {
                    "code": symbol, "fields": ",".join(["date", "code", *n.BAR_FIELDS, *n.VALUATION_FIELDS]),
                    "start_date": str(self.start), "end_date": str(n.END),
                    "frequency": "d", "adjustflag": "3",
                }))
                return n.equity_daily(raw)
            result = self.attempt(f"stock_daily/{ticker}", daily)
            if result is not None:
                bar, valuation = result
                bars.append(bar)
                valuations.append(valuation)
                self.coverage(f"stock/{ticker}", calendar, bar["trade_date"])
                self.report["coverage"][f"stock/{ticker}"]["suspended_rows"] = int(bar["trade_status"].eq(0).sum())
            for endpoint in n.QUARTERLY:
                observations = []
                for period in periods:
                    def quarter():
                        raw = self.raw.load(self.bao, Request("financial_quarterly", endpoint, {
                            "code": symbol, "year": period.year, "quarter": period.quarter,
                        }))
                        frame = n.financial(raw, endpoint, calendar, verified)
                        if len(frame) and not frame["report_period"].eq(period.end_time.date()).all():
                            raise ValueError(f"Unexpected report period for {period}")
                        return frame
                    frame = self.attempt(f"{endpoint}/{ticker}/{period}", quarter)
                    if frame is not None:
                        observations.extend(frame["report_period"])
                        financials[endpoint].append(frame)
                self.coverage(f"{endpoint}/{ticker}", [p.end_time.date() for p in periods], observations)
        for name, pieces in (("stock_daily_bar", bars), ("stock_daily_valuation", valuations)):
            if pieces:
                self.attempt(name, lambda: self.save(
                    name, pd.concat(pieces), ["ticker", "trade_date"], ["trade_date"],
                ))
        for endpoint, pieces in financials.items():
            name = f"financial_{endpoint.removeprefix('query_').removesuffix('_data')}"
            self.attempt(name, lambda: self.save(
                name, pd.concat(pieces), ["ticker", "report_period", "source", "endpoint", "version_id"],
                ["report_period", "announcement_date", "available_from"],
            ))
            if name in self.report["tables"]:
                self.report["tables"][name]["pit_verified_rows"] = int(
                    pd.concat(pieces)["available_from"].notna().sum()
                )

    def run(self, args):
        result = self.attempt("baseline", lambda: self.universe(args.baseline))
        if args.audit_open:
            self.attempt("audit_open", lambda: self.audit_open(result[0] if result else None))
        calendar = self.attempt("calendar", self.calendar)
        industries = self.attempt("sw_classification", lambda: self.classifications(
            args.sw_events, args.sw_mapping, args.sw_2021_snapshot,
        ))
        units = pd.DataFrame(columns=["index_code"])
        if args.sw_units:
            units = self.attempt("sw_units", lambda: self.local("sw_units", args.sw_units))
        if units is not None:
            pieces = []
            for code in args.industries:
                bar = self.attempt(f"sw_index/{code}", lambda: self.industry_bar(code, units, calendar))
                if bar is not None:
                    pieces.append(bar)
            if pieces:
                self.attempt("sw_index_daily_bar", lambda: self.save(
                    "sw_index_daily_bar", pd.concat(pieces),
                    ["index_code", "series_version", "trade_date"], ["trade_date"],
                ))
        if result is None or calendar is None or industries is None:
            return
        _, lifecycle = result
        sample = self.attempt("pilot_selection", lambda: n.choose_sample(
            lifecycle, industries, args.industries, args.per_industry,
        ))
        if sample is None:
            return
        self.save("pilot_sample", sample.drop(columns="source_update_date", errors="ignore"),
                  ["ticker"], ["snapshot_date", "list_date", "delist_date"])
        self.report["sample"] = sample["ticker"].tolist()
        self.report["industry_history_basis"] = "source effective dates; contemporaneous visibility unverified"
        intervals = industries.loc[
            industries["ticker"].isin(sample["ticker"])
            & industries["valid_from"].le(n.END)
            & (industries["valid_to"].isna() | industries["valid_to"].gt(self.start))
        ].copy()
        intervals["valid_to"] = intervals["valid_to"].where(intervals["valid_to"].le(n.AFTER_END), n.AFTER_END)
        self.save("sw_industry_membership", intervals, ["ticker", "valid_from"],
                  ["valid_from", "valid_to", "source_valid_from", "source_update_date"])
        for ticker, group in intervals.groupby("ticker"):
            known = set()
            for row in group.dropna(subset=["sw_l1_code"]).itertuples(index=False):
                known.update(day for day in calendar if row.valid_from <= day < row.valid_to)
            self.coverage(f"sw_membership/{ticker}", calendar, known)
        verified = pd.DataFrame(columns=["version_id", "source_ref"])
        if args.financial_evidence:
            verified = self.attempt("financial_evidence", lambda: self.local(
                "financial_evidence", args.financial_evidence,
            ).replace("", pd.NA).dropna(subset=["version_id", "source_ref"]))
        if verified is not None:
            self.stocks(sample, calendar, verified)
            coverage = self.report["coverage"].values()
            financial_tables = [stats for name, stats in self.report["tables"].items()
                                if name.startswith("financial_")]
            if financial_tables and not any(stats.get("pit_verified_rows") for stats in financial_tables):
                self.report["issues"].append({
                    "step": "financial_pit", "error": "No financial versions verified against dated disclosures",
                })
            if not self.report["issues"] and not any(row["missing"] or row["unexpected"] for row in coverage):
                self.report["status"] = "pilot_collected"

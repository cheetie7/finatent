from datetime import date
from hashlib import sha256
import json

import pandas as pd

ANCHOR = date(2020, 1, 2)
START = date(2020, 1, 1)
END = date(2025, 12, 31)
AFTER_END = date(2026, 1, 1)

BAR_FIELDS = {
    "open": "open", "high": "high", "low": "low", "close": "close",
    "preclose": "preclose", "volume": "volume_shares", "amount": "amount_cny",
    "turn": "turnover", "pctChg": "pct_change",
    "tradestatus": "trade_status", "isST": "is_st",
}
VALUATION_FIELDS = {
    "peTTM": "pe_ttm", "pbMRQ": "pb_mrq", "psTTM": "ps_ttm",
    "pcfNcfTTM": "pcf_ncf_ttm",
}
QUARTERLY = (
    "query_profit_data", "query_operation_data", "query_growth_data",
    "query_balance_data", "query_cash_flow_data", "query_dupont_data",
)


def dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="mixed", errors="coerce").astype("date32[pyarrow]")


def tickers(series: pd.Series) -> pd.Series:
    codes = series.astype("string").str.strip().str.upper()
    codes = codes.str.replace(r"^(SH|SZ|BJ)\.?(\d{6})$", r"\2.\1", regex=True)
    if not codes.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").fillna(False).all():
        raise ValueError("Expected exchange-qualified six-digit stock codes")
    return codes


def numbers(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"—": None, "--": None, "": None}), errors="coerce").astype("Float64")


def base_universe(snapshots: pd.DataFrame, securities: pd.DataFrame):
    members = snapshots.assign(ticker=tickers(snapshots["ticker"]),
                               snapshot_date=dates(snapshots["snapshot_date"]))
    counts = members.groupby("index_code")["ticker"].nunique().to_dict()
    if (counts != {"000300": 300, "000905": 500} or len(members) != 800
            or members["ticker"].duplicated().any()
            or not members["snapshot_date"].eq(ANCHOR).all()
            or not members["source_ref"].str.strip().ne("").all()):
        raise ValueError(f"Invalid 2020-01-02 constituent snapshot: {counts}, "
                         f"{members['ticker'].nunique()} distinct securities")

    equity = securities.loc[securities["type"].eq("1")].copy()
    equity["ticker"] = tickers(equity["code"])
    equity["list_date"] = dates(equity["ipoDate"])
    equity["delist_date"] = dates(equity["outDate"])
    # Inactive securities with an unknown exit date cannot establish continuity.
    equity["lifecycle_known"] = (
        equity["list_date"].notna()
        & (equity["outDate"].fillna("").eq("") | equity["delist_date"].notna())
        & (equity["status"].eq("1") | equity["delist_date"].notna())
    )
    lifecycle = members.merge(
        equity[["ticker", "list_date", "delist_date", "lifecycle_known"]],
        on="ticker", how="left", validate="one_to_one",
    )
    if lifecycle["list_date"].map(lambda d: pd.notna(d) and d > ANCHOR).any():
        raise ValueError("Baseline contains securities not listed at the snapshot date")
    listed = lifecycle["list_date"].map(lambda d: pd.notna(d) and d <= START)
    survived = lifecycle["delist_date"].map(lambda d: pd.isna(d) or d > END)
    lifecycle["eligible"] = listed & survived & lifecycle["lifecycle_known"].eq(True)
    return members, lifecycle


def add_sw2021_archive(events: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    """Confirm unchanged codes at the end-of-July 2021 taxonomy transition."""
    switch = date(2021, 7, 30)
    observed = date(2021, 7, 31)
    event_dates = dates(events["start_date"])
    previous = events.loc[event_dates.le(observed)].assign(event_date=event_dates)
    previous = previous.sort_values("event_date").drop_duplicates("symbol", keep="last")
    previous = previous.loc[previous["event_date"].lt(switch), ["symbol", "industry_code"]]

    archive = snapshot.loc[snapshot["交易所"].eq("A股"), ["股票代码", "行业代码"]].copy()
    archive["symbol"] = tickers(archive["股票代码"]).str[:6]
    archive["industry_code"] = archive["行业代码"].astype("string")
    confirmed = previous.merge(archive[["symbol", "industry_code"]].drop_duplicates(),
                               on=["symbol", "industry_code"], how="inner")
    confirmed = confirmed.assign(
        start_date=observed, update_time=observed,
        source_ref="https://www.swsresearch.com/swindex/pdf/SwClass2021/SwClass.rar",
    )
    return pd.concat([events, confirmed], ignore_index=True)


def industry_intervals(events: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    symbols = events["symbol"].astype("string").str.zfill(6)
    # Official A-share file contains codes without exchange suffixes.
    events["ticker"] = symbols + symbols.str[0].map({
        "0": ".SZ", "3": ".SZ", "6": ".SH", "4": ".BJ",
        "8": ".BJ", "9": ".BJ",
    }).astype("string")
    events["valid_from"] = dates(events["start_date"])
    events["source_update_date"] = dates(events["update_time"])
    events["source_industry_code"] = events["industry_code"].astype("string").str.zfill(6)
    events = events.dropna(subset=["ticker", "valid_from"])
    keys = ["ticker", "valid_from"]
    conflicts = events.groupby(keys)["source_industry_code"].nunique()
    if conflicts.gt(1).any():
        raise ValueError("Conflicting industry classifications for the same stock and date")
    events = events.sort_values(keys + ["source_update_date"]).drop_duplicates(keys, keep="last")
    events["valid_to"] = events.groupby("ticker")["valid_from"].shift(-1)
    columns = ["ticker", "valid_from", "valid_to", "source_update_date",
               "source_industry_code", "source_ref"]
    events = events[columns]
    events["source_valid_from"] = events["valid_from"]
    earliest = date(2019, 1, 1)
    events = events.loc[events["valid_to"].isna() | events["valid_to"].gt(earliest)].copy()
    events["valid_from"] = events["valid_from"].where(events["valid_from"].ge(earliest), earliest)

    mapping = mapping.copy()
    mapping["mapping_from"] = dates(mapping["mapping_from"])
    mapping["mapping_to"] = dates(mapping["mapping_to"])
    merged = events.merge(mapping, on="source_industry_code", how="left", suffixes=("", "_dictionary"))
    applies = (
        merged["mapping_from"].le(merged["valid_from"])
        & (merged["mapping_to"].isna() | merged["valid_from"].lt(merged["mapping_to"]))
    )
    mapped = merged.loc[applies]
    if mapped.duplicated(keys).any():
        raise ValueError("Overlapping industry dictionary mappings")
    fields = ["taxonomy_version", "sw_l1_code", "sw_l1_name", "source_ref_dictionary"]
    result = events.merge(mapped[keys + fields + ["mapping_to"]], on=keys, how="left",
                          validate="one_to_one")
    ends_at_mapping = result["mapping_to"].notna() & (
        result["valid_to"].isna() | result["valid_to"].gt(result["mapping_to"])
    )
    result.loc[ends_at_mapping, "valid_to"] = result.loc[ends_at_mapping, "mapping_to"]
    return result.drop(columns="mapping_to")


def choose_sample(lifecycle, industries, industry_codes, per_industry):
    active = industries.loc[
        industries["valid_from"].le(ANCHOR)
        & (industries["valid_to"].isna() | industries["valid_to"].gt(ANCHOR))
    ]
    candidates = lifecycle.loc[lifecycle["eligible"]].merge(
        active[["ticker", "sw_l1_code"]], on="ticker", how="inner", validate="one_to_one",
    )
    samples = []
    for code in industry_codes:
        group = candidates.loc[candidates["sw_l1_code"].eq(code)].sort_values("ticker")
        if len(group) < per_industry:
            raise ValueError(f"{code}: only {len(group)} verified candidates at baseline")
        preferred = group.groupby(["index_code", group["ticker"].str[-2:]]).cumcount()
        samples.append(group.assign(rank=preferred).sort_values(["rank", "ticker"]).head(per_industry))
    return pd.concat(samples, ignore_index=True).drop(columns="rank")


def equity_daily(raw):
    daily = raw.rename(columns={"date": "trade_date", **BAR_FIELDS, **VALUATION_FIELDS}).copy()
    daily["ticker"] = tickers(daily["code"])
    daily["trade_date"] = dates(daily["trade_date"])
    for name in (BAR_FIELDS | VALUATION_FIELDS).values():
        daily[name] = numbers(daily[name])
    for name in ("turnover", "pct_change"):
        daily[name] /= 100
    for name in ("trade_status", "is_st", "volume_shares"):
        daily[name] = daily[name].astype("Int64")
    keys = ["ticker", "trade_date"]
    return daily[keys + list(BAR_FIELDS.values())], daily[keys + list(VALUATION_FIELDS.values())]


def financial(raw, endpoint, calendar, verified):
    identity = ["code", "statDate", "pubDate"]
    metrics = [name for name in raw if name not in identity]
    frame = raw.rename(columns={"statDate": "report_period", "pubDate": "announcement_date"}).copy()
    frame["ticker"] = tickers(frame.pop("code"))
    frame["version_id"] = [
        sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
        for row in raw.to_dict("records")
    ]
    frame["source"] = "baostock"
    frame["endpoint"] = endpoint
    frame["report_period"] = dates(frame["report_period"])
    frame["announcement_date"] = dates(frame["announcement_date"])
    for name in metrics:
        frame[name] = numbers(frame[name])
    frame = frame.merge(verified[["version_id", "source_ref"]], on="version_id",
                        how="left", validate="many_to_one")
    sessions = pd.DatetimeIndex(calendar)
    announced = pd.to_datetime(frame["announcement_date"])
    eligible = frame["source_ref"].notna() & announced.notna() & frame["report_period"].notna()
    eligible &= announced.ge(pd.to_datetime(frame["report_period"]))
    positions = sessions.searchsorted(announced, side="right")
    frame["available_from"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    valid = eligible & (positions < len(sessions))
    frame.loc[valid, "available_from"] = sessions.take(positions[valid]).to_numpy()
    frame["available_from"] = dates(frame["available_from"])
    return frame


def financial_as_of(frame: pd.DataFrame, as_of: date) -> pd.DataFrame:
    visible = frame.loc[frame["available_from"].notna() & frame["available_from"].le(as_of)]
    keys = ["ticker", "endpoint", "report_period"]
    latest = visible.sort_values(["available_from", "announcement_date"])
    conflicts = latest.drop_duplicates().duplicated(keys + ["available_from", "announcement_date"])
    if conflicts.any():
        raise ValueError("Conflicting verified financial versions have the same publication date")
    return latest.drop_duplicates(keys, keep="last")

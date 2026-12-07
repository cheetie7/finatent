import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.pipeline.factors import FACTORS, TIMESERIES, financial_features, finite, stock_features
from data.pipeline.industry_features import (
    INDEX_START, INDUSTRY, industry_features, join_industry, membership_for_dates,
)
from data.pipeline.labels import HISTORY_WINDOW, HORIZON, SPLITS, make_labels, periods
from data.pipeline.market_features import MARKET, market_features
from data.historical.storage import write_parquet


KEYS = ["ts_code", "trade_date", "industry_code"]
TS_COLUMNS = tuple(f"ts__{name}" for name in TIMESERIES)
FEATURES = (*TS_COLUMNS, *FACTORS, *INDUSTRY, *MARKET)
LOG1P = {"ts__trading_amount": 1.0, "ts__market_cap": 1.0, "amihud_20d": 1e9}
DEFINITIONS = {
    "daily_return": ("close/preclose - 1, exchange ex-rights reference", "stock_daily_bar.close,preclose", "ratio"),
    "high_low_range": ("(high-low)/actual prior session close", "stock_daily_bar.high,low,close", "ratio"),
    "volume_change": ("volume/volume[t-1] - 1", "stock_daily_bar.volume_shares", "ratio"),
    "turnover_rate": ("daily turnover fraction", "stock_daily_bar.turnover", "ratio"),
    "trading_amount": ("daily turnover amount", "stock_daily_bar.amount_cny", "CNY"),
    "pe_ttm": ("TTM price/earnings, nonpositive policy configurable", "stock_daily_valuation.pe_ttm", "multiple"),
    "pb": ("most recent quarter price/book", "stock_daily_valuation.pb_mrq", "multiple"),
    "market_cap": ("historical daily total market cap", "stock_market_cap.market_cap_cny", "CNY"),
    "max_drawdown_60d": ("max(1 - price/running_peak) within 60 adjusted closes", "stock_daily_bar.close,preclose", "ratio"),
    "turnover_mean_20d": ("20-session mean turnover", "stock_daily_bar.turnover", "ratio"),
    "volume_ratio_20d": ("5-session mean volume / 20-session mean volume", "stock_daily_bar.volume_shares", "multiple"),
    "amihud_20d": ("20-session mean abs(adjusted daily return)/amount in CNY", "stock_daily_bar.close,preclose,amount_cny", "1/CNY"),
    "ps_ttm": ("TTM price/sales", "stock_daily_valuation.ps_ttm", "multiple"),
    "roe": ("latest disclosed average ROE", "financial_statements.roe or financial_profit.roeAvg,available_from,announcement_date", "ratio"),
    "roic": ("latest disclosed ROIC", "financial_statements.roic,available_from,announcement_date", "ratio"),
    "gross_margin": ("latest disclosed gross margin", "financial_statements.gross_margin or financial_profit.gpMargin,available_from,announcement_date", "ratio"),
    "cfo_to_net_income": ("YTD CFO / same-period YTD parent net income", "financial_cash_amount.cfo_ytd_cny and financial_statements.net_income_parent_ytd_cny,available_from,announcement_date", "multiple"),
    "revenue_yoy": ("(YTD revenue - prior comparable YTD revenue)/abs(prior)", "financial_statements.revenue_ytd_cny,report_period,available_from,announcement_date", "ratio"),
    "net_income_yoy": ("(YTD parent net income - prior comparable YTD parent net income)/abs(prior), or verified reported YOYPNI", "financial_statements.net_income_parent_ytd_cny or financial_growth.YOYPNI,report_period,available_from,announcement_date", "ratio"),
    "log_market_cap": ("ln(total market cap in CNY)", "stock_market_cap.market_cap_cny", "ln(CNY)"),
    "industry_pe": ("historical SW2021 industry PE", "sw_index_daily_indicators.industry_pe", "multiple"),
    "industry_pb": ("historical SW2021 industry PB", "sw_index_daily_indicators.industry_pb", "multiple"),
    "industry_revenue_growth": ("historical SW2021 industry revenue YoY", "sw_industry_fundamentals.industry_revenue_growth", "ratio"),
    "industry_net_income_growth": ("historical SW2021 industry parent net income YoY", "sw_industry_fundamentals.industry_net_income_growth", "ratio"),
    "industry_gross_margin": ("historical SW2021 industry gross margin", "sw_industry_fundamentals.industry_gross_margin", "ratio"),
    "industry_roe": ("historical SW2021 industry ROE", "sw_industry_fundamentals.industry_roe", "ratio"),
    "market_return_20d": ("CSI800 close[t]/close[t-20]-1", "csi800_daily_bar.close", "ratio"),
    "market_volatility_20d": ("sample std of CSI800 daily returns over 20 sessions", "csi800_daily_bar.close", "ratio"),
    "market_turnover_20d": ("20-session mean of CSI800 turnover, or equal-weighted active pilot-stock turnover", "csi800_daily_bar.turnover or stock_daily_bar.turnover,trade_status", "ratio"),
}
for window in (5, 20, 60, 120):
    DEFINITIONS[f"momentum_{window}d"] = (
        f"adjusted close[t]/adjusted close[t-{window}]-1",
        "stock_daily_bar.close,preclose", "ratio",
    )
for window in (20, 60):
    DEFINITIONS[f"volatility_{window}d"] = (
        f"sample std of {window} adjusted daily returns", "stock_daily_bar.close,preclose", "ratio",
    )
    DEFINITIONS[f"industry_return_{window}d"] = (
        f"SW2021 industry close[t]/close[t-{window}]-1, same calendar",
        "sw_index_daily_bar.close; sw_industry_membership.sw_l1_code,valid_from,valid_to,taxonomy_version",
        "ratio",
    )

GAPS = {
    "market_cap": "no daily historical total capitalization in phase 1",
    "log_market_cap": "no daily historical total capitalization in phase 1",
    "roe": "no verified vintage for phase-1 ROE observations",
    "gross_margin": "no verified vintage for phase-1 gross margins",
    "net_income_yoy": "no verified vintage for phase-1 YOYPNI observations",
    "roic": "ROIC absent from phase-1 financial endpoints",
    "cfo_to_net_income": "no verified matched YTD cash flow and parent net income amounts",
    "revenue_yoy": "no verified comparable YTD operating revenue amounts",
    **{name: "no reliable local historical industry observations" for name in INDUSTRY[2:]},
    "market_return_20d": "no local CSI800 index closes",
    "market_volatility_20d": "no local CSI800 index closes",
}


def apply_scaling(raw, parameters):
    scaled = pd.DataFrame(index=raw.index)
    for col, param in parameters.items():
        values = finite(raw[col])
        if param["transform"] == "log1p":
            values = np.log1p(values.where(values.ge(0)) * param["input_multiplier"])
        if param["mean"] is None:
            scaled[col] = np.nan
        else:
            scaled[col] = (values.clip(param["lower"], param["upper"]) - param["mean"]) / param["scale"]
    return scaled


def fit_scaling(raw, train_mask, lower, upper):
    params = {}
    for col in FEATURES:
        transform = "log1p" if col in LOG1P else "identity"
        fit = finite(raw.loc[train_mask, col]).dropna()
        if transform == "log1p":
            fit = np.log1p(fit.loc[fit.ge(0)] * LOG1P[col])
        params[col] = dict(transform=transform, input_multiplier=LOG1P.get(col, 1.0),
                           n=int(len(fit)), lower=None, upper=None,
                           mean=None, scale=None)
        if len(fit):
            lo, hi = (float(n) for n in fit.quantile([lower, upper]))
            clipped = fit.clip(lo, hi)
            scale = float(clipped.std(ddof=0))
            params[col].update(lower=lo, upper=hi, mean=float(clipped.mean()),
                               scale=scale if scale > 0 else 1.0)
    return params


def input_tables(source):
    tables = {}
    names = {
        "pilot_sample": (),
        "index_baseline_members": (),
        "security_lifecycle": (),
        "trading_calendar": ("trade_date",),
        "stock_daily_bar": ("trade_date",),
        "stock_daily_valuation": ("trade_date",),
        "sw_index_daily_bar": ("trade_date",),
        "sw_industry_membership": ("valid_from", "valid_to"),
        "financial_profit": (),
        "financial_growth": (),
    }
    supplements = {
        "financial_statements": (), "financial_cash_amount": (),
        "csi800_daily_bar": ("trade_date",), "stock_market_cap": ("trade_date",),
        "sw_index_daily_indicators": ("trade_date",),
        "sw_industry_fundamentals": ("trade_date",),
    }
    names.update({name: dates for name, dates in supplements.items()
                  if (source / f"{name}.parquet").exists()})
    for name, dates in names.items():
        frame = pd.read_parquet(source / f"{name}.parquet")
        for col in dates:
            frame[col] = pd.to_datetime(frame[col])
        tables[name] = frame
    return tables


def identify(frame, ticker, codes):
    frame = frame.assign(ts_code=ticker, trade_date=frame.index, industry_code=codes)
    return frame[[*KEYS, *(name for name in frame if name not in KEYS)]]


def build(source, output, *, epsilon=1e-12, negative_pe="null", lower=0.01, upper=0.99):
    tables = input_tables(source)
    tickers = sorted(tables["pilot_sample"]["ticker"].unique())
    members = set(tables["index_baseline_members"]["ticker"])
    eligible_pool = set(tables["security_lifecycle"].loc[lambda x: x["eligible"], "ticker"])
    if not set(tickers) <= members & eligible_pool:
        raise ValueError("Pilot contains stocks outside the fixed continuously listed baseline")
    calendar = tables["trading_calendar"]
    dates = pd.DatetimeIndex(calendar.loc[calendar["is_open"], "trade_date"].sort_values(),
                             name="trade_date")
    dates = dates[dates <= SPLITS["test"][1]]
    bars = tables["stock_daily_bar"].loc[lambda x: x["ticker"].isin(tickers)]
    daily = bars.merge(tables["stock_daily_valuation"], on=["ticker", "trade_date"],
                       how="left", validate="one_to_one")
    cap = tables.get("stock_market_cap")
    if cap is not None:
        daily = daily.merge(cap[["ticker", "trade_date", "market_cap_cny"]],
                            on=["ticker", "trade_date"], how="left", validate="one_to_one")
    membership = membership_for_dates(tickers, dates, tables["sw_industry_membership"])
    index_bars = tables["sw_index_daily_bar"]
    daily_industry = tables.get("sw_index_daily_indicators")
    if daily_industry is not None:
        supplemental = daily_industry[["industry_code", "trade_date", "close"]].rename(
            columns={"industry_code": "index_code"},
        )
        supplemental["index_code"] += ".SI"
        keys = ["index_code", "trade_date"]
        closes = index_bars.set_index(keys)["close"]
        other = supplemental.set_index(keys)["close"]
        overlap = closes.index.intersection(other.index)
        if (closes.loc[overlap] - other.loc[overlap]).abs().gt(0.02).any():
            raise ValueError("SW close differs between official daily sources")
        index_bars = closes.combine_first(other).reset_index()
    industry_closes, industry = industry_features(dates, index_bars, epsilon)
    if daily_industry is not None:
        fields = ["industry_pe", "industry_pb"]
        observed = daily_industry.set_index(["industry_code", "trade_date"])[fields]
        industry[fields] = observed.reindex(industry.index)
    sector_fundamentals = tables.get("sw_industry_fundamentals")
    if sector_fundamentals is not None:
        fields = list(INDUSTRY[4:])
        observed = sector_fundamentals.set_index(["industry_code", "trade_date"])[fields]
        industry[fields] = observed.reindex(industry.index)
    benchmark = tables.get("csi800_daily_bar")
    if benchmark is not None and not benchmark["index_code"].isin(["000906", "000906.SH"]).all():
        raise ValueError("Expected only CSI800 index code 000906")
    market, market_meta = market_features(dates, bars, epsilon, benchmark)
    all_features, all_labels, all_splits = [], [], []
    for ticker in tickers:
        stock = daily.loc[daily["ticker"].eq(ticker)].set_index("trade_date").reindex(dates)
        code = membership[ticker]
        base = stock_features(stock, epsilon, negative_pe)
        profit = tables["financial_profit"].loc[lambda x: x["ticker"].eq(ticker)]
        growth = tables["financial_growth"].loc[lambda x: x["ticker"].eq(ticker)]
        statements = tables.get("financial_statements")
        if statements is not None:
            statements = statements.loc[statements["ticker"].eq(ticker)]
        cashflow = tables.get("financial_cash_amount")
        if cashflow is not None:
            cashflow = cashflow.loc[cashflow["ticker"].eq(ticker)]
        finance = financial_features(dates, profit, growth, statements, epsilon, cashflow)
        series = base[list(TIMESERIES)].set_axis(TS_COLUMNS, axis=1)
        features = pd.concat([series, base.join(finance)[list(FACTORS)],
                              join_industry(code, industry), market], axis=1)
        labels, splits = make_labels(stock, base["daily_return"], code, industry_closes)
        all_features.append(identify(features, ticker, code))
        all_labels.append(identify(labels, ticker, code))
        all_splits.append(identify(splits, ticker, code))

    raw = pd.concat(all_features, ignore_index=True)
    labels = pd.concat(all_labels, ignore_index=True)
    splits = pd.concat(all_splits, ignore_index=True)
    session_splits = periods(dates)
    fit_dates = dates[session_splits.eq("train").fillna(False)
                      & session_splits.shift(-HORIZON).eq("train").fillna(False)]
    fit_mask = raw["trade_date"].isin(fit_dates)
    parameters = fit_scaling(raw, fit_mask, lower, upper)
    features = raw[KEYS].join(apply_scaling(raw, parameters))
    formal = raw["trade_date"].ge(SPLITS["train"][0])
    manifest = {
        "schema_version": 1,
        "universe": {"policy": "fixed_2020_csi800_continuous_listing", "count": len(tickers),
                     "tickers": tickers, "survivorship_selection": True},
        "input_tables": {
            name: sha256((source / f"{name}.parquet").read_bytes()).hexdigest() for name in tables
        },
        "identifiers": KEYS,
        "feature_groups": {"stock_timeseries": TS_COLUMNS, "stock_factors": FACTORS,
                           "industry": INDUSTRY, "market": MARKET},
        "feature_order": FEATURES,
        "warmup": {"first_session": dates.min().date().isoformat(),
                   "saved_in_features_only": True},
        "splits": SPLITS,
        "history_window_sessions": HISTORY_WINDOW,
        "label": {"name": "label", "horizon_sessions": HORIZON,
                  "formula": "product(close/preclose for t+1..t+20)-1 minus (SW2021 close[t+20]/close[t]-1)",
                  "industry_selection": "sector effective at t, held fixed through the label endpoint",
                  "stock_endpoints": "trade_status=1 required at t and t+20",
                  "units": "ratio", "kept_separate_from_features": True,
                  "invalid_or_cross_boundary_target": None},
        "industry": {"taxonomy": "SW2021", "index_first_usable_date": INDEX_START.date().isoformat(),
                     "membership": "historical effective intervals; contemporaneous disclosure versions unverified",
                     "fundamentals_policy": (
                         "monthly checkpoint of historical members; latest comparable YTD fiscal period "
                         "with 80% eligible constituent coverage per metric; equal-weight ROE"
                         if sector_fundamentals is not None else "no historical aggregate available"
                     )},
        "market": market_meta,
        "financial_pit": "available_from strictly after announcement_date; Eastmoney versions first usable after the provider update date; latest available fiscal period; YTD compared to same fiscal quarter",
        "rules": {"epsilon": epsilon, "negative_pe": negative_pe, "missing": "null, no imputation",
                  "windows": "exchange sessions, no skipping or filling missing observations"},
        "normalization": {"fit_period": "train only, dates whose 20-day end is also in train",
                          "fit_first_date": fit_dates.min().date().isoformat(),
                          "fit_last_date": fit_dates.max().date().isoformat(),
                          "fit_rows": int(fit_mask.sum()),
                          "winsor_quantiles": [lower, upper], "scaler": "population z-score",
                          "parameters": parameters},
        "features": [],
        "counts": {"feature_rows": len(features), "formal_rows": len(labels),
                   "valid_labels": int(labels["label"].notna().sum()),
                   "eligible_by_split": splits["split"].value_counts().to_dict(),
                   "split_exclusions": splits.loc[~splits["eligible"], "reason"].value_counts().to_dict()},
    }
    for column in FEATURES:
        name = column.removeprefix("ts__")
        definition, fields, unit = DEFINITIONS[name]
        missing = float(raw.loc[formal, column].isna().mean())
        manifest["features"].append({
            "name": name, "column": column, "definition": definition, "source_fields": fields,
            "raw_unit": unit, "output_unit": "z_score", "raw_missing_rate": missing,
            "output_missing_rate": float(features.loc[formal, column].isna().mean()),
            "missing_by_period": {
                split: float(raw.loc[raw["trade_date"].between(*bounds), column].isna().mean())
                for split, bounds in SPLITS.items()
            },
            "unavailable_reason": GAPS.get(name) if missing == 1 else None,
            "normalization": parameters[column],
        })

    from data.pipeline.validate_features import validate

    validate(features, labels, splits, manifest)
    for name, frame in (("features", features), ("labels", labels), ("splits", splits)):
        for date_col in ("trade_date", "target_end_date"):
            if date_col in frame:
                frame[date_col] = frame[date_col].astype("date32[pyarrow]")
        write_parquet(frame, output / f"{name}.parquet")
    (output / "feature_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return manifest


def main():
    data = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build features from existing phase-1 files")
    parser.add_argument("--source", type=Path, default=data / "normalized" / "pilot_2019_2025")
    parser.add_argument("--output", type=Path, default=data / "processed")
    parser.add_argument("--negative-pe", choices=("null", "keep"), default="null")
    parser.add_argument("--epsilon", type=float, default=1e-12)
    parser.add_argument("--winsor", type=float, nargs=2, default=(0.01, 0.99))
    args = parser.parse_args()
    lower, upper = args.winsor
    if not 0 <= lower < upper <= 1 or not np.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("Require 0 <= lower < upper <= 1 and a positive finite epsilon")
    manifest = build(args.source, args.output, epsilon=args.epsilon, negative_pe=args.negative_pe,
                     lower=lower, upper=upper)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

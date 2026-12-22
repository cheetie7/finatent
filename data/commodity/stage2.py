"""Build provisional commodity-model features and calendar-aligned 60-day labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.historical.storage import write_parquet


FEATURES = ["commodity_return_1d", "commodity_return_20d", "commodity_return_60d",
            "commodity_volatility_20d", "stock_return_1d", "stock_return_20d",
            "stock_return_60d", "stock_volatility_20d", "log_amount",
            "turnover", "pb_mrq", "pe_ttm", "ps_ttm", "pcf_ncf_ttm",
            "roe_pit", "roic_pit", "gross_margin_pit", "net_margin_pit",
            "debt_ratio_pit", "current_ratio_pit"]
def build(config_path="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    splits = cfg["stage2_splits"]
    root = Path(cfg["data_dir"])
    inputs = root / "stock_inputs"
    out = root / "stage2_initial"
    out.mkdir(exist_ok=True)
    calendar = pd.read_parquet(cfg["trading_calendar_path"])
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open, "trade_date"]).sort_values().unique())
    sessions = sessions[(sessions >= pd.Timestamp(cfg["fetch_start"])) &
                        (sessions <= pd.Timestamp(cfg["end"]))]
    mapping = pd.read_parquet(root / "commodity_stock_mapping_initial.parquet")
    bars = pd.read_parquet(inputs / "stock_daily_bar.parquet")
    values = pd.read_parquet(inputs / "stock_daily_valuation.parquet")
    factors = pd.read_parquet(inputs / "stock_adjust_factor.parquet")
    finance = pd.read_parquet(inputs / "financial_statements.parquet")
    balance = pd.read_parquet(inputs / "balance_sheet.parquet")
    features, labels, boundary_rows = [], [], []
    commodity_cache = {}
    for commodity in mapping.commodity.unique():
        raw = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        raw.trade_date = pd.to_datetime(raw.trade_date)
        raw.available_from = pd.to_datetime(raw.available_from)
        if raw.trade_date.duplicated().any():
            raise ValueError(f"Duplicate commodity date: {commodity}")
        # Same-day release time is unverified; use only the previous market session's observation.
        price = pd.to_numeric(raw.set_index("trade_date").raw_price, errors="coerce")
        known = raw.set_index("trade_date").available_from
        price = price.where(known <= price.index).reindex(sessions).ffill().shift(1)
        c = pd.DataFrame(index=sessions)
        for n in (1, 20, 60):
            c[f"commodity_return_{n}d"] = price.pct_change(n, fill_method=None)
        c["commodity_volatility_20d"] = c.commodity_return_1d.rolling(20).std()
        commodity_cache[commodity] = c
    for ticker, links in mapping.groupby("ticker"):
        bar = bars.loc[bars.ticker.eq(ticker)].copy()
        bar.trade_date = pd.to_datetime(bar.trade_date)
        if bar.trade_date.duplicated().any():
            raise ValueError(f"Duplicate stock date: {ticker}")
        bar = bar.set_index("trade_date").reindex(sessions)
        fac = factors.loc[factors.ticker.eq(ticker), ["effective_date", "backward_factor"]].copy()
        fac.effective_date = pd.to_datetime(fac.effective_date)
        factor = fac.sort_values("effective_date").set_index("effective_date").backward_factor.reindex(sessions, method="ffill")
        adjusted = pd.to_numeric(bar.close, errors="coerce") * factor
        active = bar.trade_status.eq(1)
        val = values.loc[values.ticker.eq(ticker)].copy()
        val.trade_date = pd.to_datetime(val.trade_date)
        val = val.set_index("trade_date").reindex(sessions)
        s = pd.DataFrame(index=sessions)
        for n in (1, 20, 60):
            s[f"stock_return_{n}d"] = adjusted.pct_change(n, fill_method=None)
        s["stock_volatility_20d"] = s.stock_return_1d.rolling(20).std()
        s["log_amount"] = np.log1p(pd.to_numeric(bar.amount_cny, errors="coerce"))
        s["turnover"] = pd.to_numeric(bar.turnover, errors="coerce")
        s["pb_mrq"] = pd.to_numeric(val.pb_mrq, errors="coerce")
        for column in ("pe_ttm", "ps_ttm", "pcf_ncf_ttm"):
            s[column] = pd.to_numeric(val[column], errors="coerce")
        fin = finance.loc[finance.ticker.eq(ticker) & finance.available_from.notna(),
                          ["available_from", "report_period", "roe", "roic", "gross_margin",
                           "revenue_ytd_cny", "net_income_parent_ytd_cny"]].copy()
        fin["available_from"] = pd.to_datetime(fin.available_from).astype("datetime64[ns]")
        fin = fin.sort_values(["available_from", "report_period"]).drop_duplicates("available_from", keep="last")
        dated = pd.merge_asof(pd.DataFrame({"trade_date": sessions.astype("datetime64[ns]")}), fin,
                              left_on="trade_date", right_on="available_from", direction="backward")
        s["roe_pit"] = dated.roe.to_numpy()
        s["roic_pit"] = dated.roic.to_numpy()
        s["gross_margin_pit"] = dated.gross_margin.to_numpy()
        s["net_margin_pit"] = (dated.net_income_parent_ytd_cny /
                                dated.revenue_ytd_cny.replace(0, np.nan)).to_numpy()
        bal = balance.loc[balance.ticker.eq(ticker) & balance.available_from.notna(),
                          ["available_from", "report_period", "TOTAL_ASSETS", "TOTAL_LIABILITIES",
                           "TOTAL_CURRENT_ASSETS", "TOTAL_CURRENT_LIAB"]].copy()
        bal["available_from"] = pd.to_datetime(bal.available_from).astype("datetime64[ns]")
        bal = bal.sort_values(["available_from", "report_period"]).drop_duplicates("available_from", keep="last")
        balance_dated = pd.merge_asof(pd.DataFrame({"trade_date": sessions.astype("datetime64[ns]")}), bal,
                                      left_on="trade_date", right_on="available_from", direction="backward")
        s["debt_ratio_pit"] = (balance_dated.TOTAL_LIABILITIES /
                                balance_dated.TOTAL_ASSETS.replace(0, np.nan)).to_numpy()
        s["current_ratio_pit"] = (balance_dated.TOTAL_CURRENT_ASSETS /
                                   balance_dated.TOTAL_CURRENT_LIAB.replace(0, np.nan)).to_numpy()
        target = adjusted.shift(-60).div(adjusted) - 1
        end_dates = pd.Series(sessions, index=sessions).shift(-60)
        for link in links.itertuples(index=False):
            common = s.join(commodity_cache[link.commodity])
            common["ticker"] = ticker
            common["commodity"] = link.commodity
            common["trade_date"] = sessions
            common["active"] = active.to_numpy()
            common["mapping_pit_verified"] = False
            common = common.loc[(common.index >= pd.Timestamp(link.valid_from)) &
                                (common.index < pd.Timestamp(link.valid_to))]
            features.append(common.reset_index(drop=True))
            label = pd.DataFrame({"ticker": ticker, "commodity": link.commodity,
                                  "trade_date": sessions, "target_end_date": end_dates.to_numpy(),
                                  "return_60d": target.to_numpy(), "active": active.to_numpy(),
                                  "target_active": active.shift(-60, fill_value=False).to_numpy()})
            label = label.loc[(label.trade_date >= pd.Timestamp(link.valid_from)) &
                              (label.trade_date < pd.Timestamp(link.valid_to))]
            label["prediction_split"] = None
            label["end_split"] = None
            for name, (start, end) in splits.items():
                label.loc[label.trade_date.between(start, end), "prediction_split"] = name
                label.loc[label.target_end_date.between(start, end), "end_split"] = name
            label["cross_split_boundary"] = label.target_end_date.notna() & label.prediction_split.ne(label.end_split)
            label["missing_60d_label"] = (label.target_end_date.isna() |
                                           label.active.eq(False) | label.target_active.eq(False) |
                                           ~np.isfinite(label.return_60d))
            label["valid_for_split"] = (~label.cross_split_boundary & ~label.missing_60d_label &
                                         label.target_end_date.lt(pd.Timestamp(link.valid_to)))
            boundary_rows.append(label[["ticker", "commodity", "trade_date", "prediction_split",
                                        "target_end_date", "cross_split_boundary", "missing_60d_label",
                                        "valid_for_split"]].copy())
            label = label.loc[label.target_end_date.lt(pd.Timestamp(link.valid_to)) &
                              label.active & label.target_active & np.isfinite(label.return_60d)]
            label["split"] = None
            for name, (start, end) in splits.items():
                selected = label.trade_date.between(start, end) & label.target_end_date.between(start, end)
                label.loc[selected, "split"] = name
            labels.append(label.loc[label.split.notna()].drop(columns=["active", "target_active"]))
    feature_table = pd.concat(features, ignore_index=True)
    label_table = pd.concat(labels, ignore_index=True)
    boundary = pd.concat(boundary_rows, ignore_index=True)
    label_table["label_end_date"] = label_table.target_end_date
    boundary["label_end_date"] = boundary.target_end_date
    keys = ["ticker", "commodity", "trade_date"]
    if feature_table.duplicated(keys).any() or label_table.duplicated(keys).any():
        raise ValueError("Duplicate feature or label key")
    write_parquet(feature_table, out / "features.parquet")
    write_parquet(label_table, out / "labels.parquet")
    write_parquet(boundary, out / "label_boundary_audit.parquet")
    split_report = []
    for (commodity, split), group in boundary.groupby(["commodity", "prediction_split"]):
        valid = group.loc[group.valid_for_split]
        split_report.append({"commodity": commodity, "split": split,
                             "valid_prediction_dates": int(valid.trade_date.nunique()),
                             "valid_stocks": int(valid.ticker.nunique()),
                             "valid_samples": len(valid),
                             "missing_label_count": int(group.missing_60d_label.sum()),
                             "cross_boundary_count": int(group.cross_split_boundary.sum()),
                             "annual_samples": {str(k): int(v) for k, v in
                                                valid.groupby(valid.trade_date.dt.year).size().items()}})
    manifest = {"feature_order": FEATURES, "horizon_market_sessions": 60,
                "commodity_release_policy": "previous_market_session",
                "mapping_point_in_time_verified": False,
                "split_bounds": splits, "feature_rows": len(feature_table),
                "label_rows": len(label_table),
                "labels_by_split": label_table.split.value_counts().to_dict(),
                "labels_by_commodity": label_table.commodity.value_counts().to_dict(),
                "split_audit": split_report}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    args = parser.parse_args()
    print(json.dumps(build(args.config), ensure_ascii=False, indent=2))

import numpy as np
import pandas as pd

from data.pipeline.factors import finite, ratio


INDUSTRY = (
    "industry_return_20d", "industry_return_60d", "industry_pe", "industry_pb",
    "industry_revenue_growth", "industry_net_income_growth",
    "industry_gross_margin", "industry_roe",
)
INDEX_START = pd.Timestamp("2021-12-13")


def membership_for_dates(tickers, dates, membership):
    rows = []
    for ticker in tickers:
        events = membership.loc[
            membership["ticker"].eq(ticker) & membership["taxonomy_version"].eq("SW2021"),
            ["valid_from", "valid_to", "sw_l1_code"],
        ].sort_values("valid_from")
        known = pd.merge_asof(pd.DataFrame({"trade_date": dates}), events,
                              left_on="trade_date", right_on="valid_from")
        active = known["valid_from"].notna() & (
            known["valid_to"].isna() | known["trade_date"].lt(known["valid_to"])
        )
        code = known["sw_l1_code"].astype("string").where(active)
        rows.append(pd.Series(code.array, index=dates, name=ticker))
    return pd.concat(rows, axis=1)


def industry_features(dates, bars, epsilon):
    closes = bars.pivot(index="trade_date", columns="index_code", values="close").reindex(dates)
    closes.columns = closes.columns.str.removesuffix(".SI")
    closes = closes.apply(finite).where(lambda f: f.gt(epsilon))
    closes.loc[closes.index < INDEX_START] = np.nan
    result = {}
    for code in closes:
        close = closes[code]
        result[code] = pd.DataFrame({
            f"industry_return_{window}d": ratio(close, close.shift(window), epsilon) - 1
            for window in (20, 60)
        }).reindex(columns=INDUSTRY)
    features = pd.concat(result, names=["industry_code", "trade_date"])
    return closes, features


def join_industry(codes, features):
    keys = pd.MultiIndex.from_arrays([codes.array, codes.index], names=features.index.names)
    return features.reindex(keys).set_axis(codes.index)

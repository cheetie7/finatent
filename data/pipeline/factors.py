import numpy as np
import pandas as pd


TIMESERIES = (
    "daily_return", "high_low_range", "volume_change", "turnover_rate",
    "trading_amount", "pe_ttm", "pb", "market_cap",
)
FACTORS = (
    "momentum_5d", "momentum_20d", "momentum_60d", "momentum_120d",
    "volatility_20d", "volatility_60d", "max_drawdown_60d",
    "turnover_mean_20d", "volume_ratio_20d", "amihud_20d",
    "pe_ttm", "pb", "ps_ttm", "roe", "roic", "gross_margin",
    "cfo_to_net_income", "revenue_yoy", "net_income_yoy", "log_market_cap",
)
FINANCIAL = FACTORS[13:19]


def finite(values):
    return values.astype("float64").replace([np.inf, -np.inf], np.nan)


def ratio(numerator, denominator, epsilon, *, signed=False):
    denominator = finite(denominator)
    magnitude = denominator.abs() if signed else denominator
    return finite(finite(numerator).div(denominator.where(magnitude.gt(epsilon))))


def stock_features(stock, epsilon=1e-12, negative_pe="null"):
    """Return factors and unscaled daily return on one stock's complete session grid."""
    close = finite(stock["close"])
    valid_close = close.gt(epsilon)
    gain = ratio(close, stock["preclose"], epsilon).where(valid_close & valid_close.shift(fill_value=False))
    daily_return = gain - 1
    # Each window independently requires every internal return. Neutral increments
    # merely maintain a numerically convenient base after an invalid segment.
    log_gain = np.log(gain)
    price = np.exp(log_gain.fillna(0).cumsum()).where(valid_close)
    volume = finite(stock["volume_shares"])
    amount = finite(stock["amount_cny"]).where(lambda s: s.ge(0))
    turnover = finite(stock["turnover"]).where(lambda s: s.ge(0))
    cap = finite(stock.get("market_cap_cny", pd.Series(np.nan, index=stock.index)))
    cap = cap.where(cap.gt(epsilon))
    pe = finite(stock["pe_ttm"])
    if negative_pe == "null":
        pe = pe.where(pe.gt(epsilon))

    frame = pd.DataFrame({
        "daily_return": daily_return,
        "high_low_range": ratio(stock["high"] - stock["low"], close.shift(), epsilon),
        "volume_change": ratio(volume, volume.shift(), epsilon) - 1,
        "turnover_rate": turnover,
        "trading_amount": amount,
        "pe_ttm": pe,
        "pb": finite(stock["pb_mrq"]),
        "market_cap": cap,
        "ps_ttm": finite(stock["ps_ttm"]),
    })
    for window in (5, 20, 60, 120):
        frame[f"momentum_{window}d"] = np.expm1(log_gain.rolling(window).sum())
    for window in (20, 60):
        frame[f"volatility_{window}d"] = daily_return.rolling(window).std(ddof=1)
    frame["max_drawdown_60d"] = price.rolling(60).apply(
        lambda window: np.max(1 - window / np.maximum.accumulate(window)), raw=True,
    ).where(log_gain.rolling(59).count().eq(59))
    frame["turnover_mean_20d"] = turnover.rolling(20).mean()
    frame["volume_ratio_20d"] = ratio(volume.rolling(5).mean(), volume.rolling(20).mean(), epsilon)
    frame["amihud_20d"] = ratio(daily_return.abs(), amount, epsilon).rolling(20).mean()
    frame["log_market_cap"] = np.log(cap)
    return frame


def disclosed_events(records, mapping):
    keys = ["available_from", "announcement_date", "report_period"]
    events = records.loc[records["available_from"].notna(), keys + list(mapping)].copy()
    for col in keys:
        events[col] = pd.to_datetime(events[col])
    events = events.loc[
        events["available_from"].gt(events["announcement_date"])
        & events["announcement_date"].ge(events["report_period"])
    ].rename(columns=mapping).drop_duplicates().sort_values(keys)
    if events.duplicated(keys).any():
        raise ValueError("Conflicting disclosed financial versions")
    return events


def asof_snapshots(snapshots, dates):
    if not snapshots:
        return pd.DataFrame(index=dates)
    return pd.DataFrame(snapshots).set_index("trade_date").reindex(dates, method="ffill").apply(finite)


def financial_features(dates, profit, growth, statements=None, epsilon=1e-12, cashflow=None):
    """Use source versions that had become observable, independently by endpoint."""
    results = pd.DataFrame(np.nan, index=dates, columns=FINANCIAL)
    for records, mapping in (
        (profit, {"roeAvg": "roe", "gpMargin": "gross_margin"}),
        (growth, {"YOYPNI": "net_income_yoy"}),
    ):
        periods = {}
        snapshots = []
        for available, rows in disclosed_events(records, mapping).groupby("available_from"):
            periods.update({row["report_period"]: row for row in rows.to_dict("records")})
            row = periods[max(periods)]
            snapshots.append({"trade_date": available, **{name: row[name] for name in mapping.values()}})
        aligned = asof_snapshots(snapshots, dates)
        results[aligned.columns] = aligned
    if statements is None:
        return results

    ytd = statements.loc[statements["period_basis"].eq("YTD")]
    mapping = {"roic": "roic", "revenue_ytd_cny": "revenue",
               "net_income_parent_ytd_cny": "net_income"}
    mapping.update({name: name for name in ("roe", "gross_margin") if name in ytd})
    earnings = disclosed_events(ytd, mapping).assign(record="earnings")
    cash = ytd if cashflow is None else cashflow.loc[cashflow["period_basis"].eq("YTD")]
    events = earnings
    if "cfo_ytd_cny" in cash:
        cfo = disclosed_events(cash, {"cfo_ytd_cny": "cfo"}).assign(record="cash")
        events = pd.concat([earnings, cfo], ignore_index=True).sort_values(
            ["available_from", "announcement_date", "report_period"],
        )
    books = {"earnings": {}, "cash": {}}
    snapshots = []
    for available, rows in events.groupby("available_from"):
        for row in rows.to_dict("records"):
            books[row["record"]][row["report_period"]] = row
        if not books["earnings"]:
            continue
        period = max(books["earnings"])
        row = books["earnings"][period]
        prior = books["earnings"].get(period - pd.DateOffset(years=1), {})
        snapshot = {name: row[name] for name in ("roic", "roe", "gross_margin") if name in mapping}
        for metric in ("revenue", "net_income"):
            current, base = row[metric], prior.get(metric, np.nan)
            snapshot[f"{metric}_yoy"] = ((current - base) / abs(base)
                                        if pd.notna(current) and pd.notna(base) and abs(base) > epsilon
                                        else np.nan)
        overlap = books["earnings"].keys() & books["cash"].keys()
        snapshot["cfo_to_net_income"] = np.nan
        if overlap:
            matched_period = max(overlap)
            income = books["earnings"][matched_period]["net_income"]
            cfo = books["cash"][matched_period]["cfo"]
            if pd.notna(income) and abs(income) > epsilon and pd.notna(cfo):
                snapshot["cfo_to_net_income"] = cfo / income
        snapshots.append({"trade_date": available, **snapshot})
    aligned = asof_snapshots(snapshots, dates)
    for name in aligned:
        results[name] = aligned[name].combine_first(results[name])
    return results

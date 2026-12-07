import numpy as np
import pandas as pd

from data.pipeline.factors import finite, ratio


MARKET = ("market_return_20d", "market_volatility_20d", "market_turnover_20d")


def market_features(dates, bars, epsilon, benchmark=None):
    frame = pd.DataFrame(np.nan, index=dates, columns=MARKET)
    turnover = finite(bars["turnover"]).where(
        bars["trade_status"].eq(1) & bars["turnover"].ge(0)
    )
    daily_proxy = turnover.groupby(bars["trade_date"]).mean().reindex(dates)
    contributors = turnover.groupby(bars["trade_date"]).count().reindex(dates, fill_value=0)
    policy = "equal_weight_observed_active_pilot_stocks"
    daily_turnover = daily_proxy
    if benchmark is not None:
        series = benchmark.set_index("trade_date").reindex(dates)
        close = finite(series["close"]).where(lambda s: s.gt(epsilon))
        frame["market_return_20d"] = ratio(close, close.shift(20), epsilon) - 1
        frame["market_volatility_20d"] = (
            (ratio(close, close.shift(), epsilon) - 1).rolling(20).std(ddof=1)
        )
        if "turnover" in series:
            daily_turnover = finite(series["turnover"]).where(lambda s: s.ge(0))
            policy = "csi800_index_turnover"
    frame["market_turnover_20d"] = daily_turnover.rolling(20).mean()
    return frame, {"turnover_policy": policy, "daily_proxy_contributors_min": int(contributors.min()),
                   "daily_proxy_contributors_max": int(contributors.max())}

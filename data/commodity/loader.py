from pathlib import Path

import pandas as pd


class CommodityLoader:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def prices(self, commodity: str, start=None, end=None, as_of=None):
        frame = pd.read_parquet(self.root / "prices" / f"{commodity}.parquet")
        dates = pd.to_datetime(frame["trade_date"])
        if start is not None:
            frame = frame.loc[dates >= pd.Timestamp(start)]
            dates = pd.to_datetime(frame["trade_date"])
        if end is not None:
            frame = frame.loc[dates <= pd.Timestamp(end)]
            dates = pd.to_datetime(frame["trade_date"])
        if as_of is not None:
            frame = frame.loc[dates <= pd.Timestamp(as_of)]
        return frame.sort_values("trade_date").reset_index(drop=True)

    def associated(self, ticker: str, as_of=None, mapping="candidate"):
        sources = {"candidate": "commodity_stock_mapping.parquet",
                   "initial": "commodity_stock_mapping_initial.parquet"}
        if mapping not in sources:
            raise ValueError(f"Unknown commodity mapping: {mapping}")
        frame = pd.read_parquet(self.root / sources[mapping])
        frame = frame.loc[frame.ticker.eq(ticker.upper())]
        if as_of is not None:
            day = pd.Timestamp(as_of)
            frame = frame.loc[(pd.to_datetime(frame.valid_from) <= day) &
                              (frame.valid_to.isna() | (pd.to_datetime(frame.valid_to) > day))]
        return frame.reset_index(drop=True)

    def stock_pool(self, as_of=None):
        frame = pd.read_parquet(self.root / "stock_pool.parquet")
        if as_of is not None:
            day = pd.Timestamp(as_of)
            frame = frame.loc[(pd.to_datetime(frame.valid_from) <= day) &
                              (pd.to_datetime(frame.valid_to) > day)]
        return frame.reset_index(drop=True)

    def multiple(self, commodities, start=None, end=None, as_of=None):
        return {name: self.prices(name, start, end, as_of) for name in commodities}

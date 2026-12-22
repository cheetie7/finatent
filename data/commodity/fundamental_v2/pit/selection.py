"""Point-in-time selection with explicit invalidation events."""
import pandas as pd

KEYS = ['ticker', 'report_period', 'field']

def available_dates(announcements, sessions):
    dates = pd.to_datetime(announcements)
    positions = sessions.searchsorted(dates, side='right')
    return pd.Series([sessions[p] if p < len(sessions) else pd.NaT for p in positions],
                     index=announcements.index, dtype="datetime64[ns]")

def select_asof(events, trade_date):
    visible = events.loc[events.available_from.notna() &
                         events.available_from.le(pd.Timestamp(trade_date))]
    # Include invalidation events in ranking, even when their value is null.
    latest = (visible.sort_values(KEYS + ['available_from', 'announcement_date', 'version_id'])
              .drop_duplicates(KEYS, keep='last'))
    return latest.reset_index(drop=True)

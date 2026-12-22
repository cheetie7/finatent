import unittest
from pathlib import Path
import pandas as pd
from selection import KEYS,available_dates,select_asof

V=Path(__file__).parents[1]
class PITTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events=pd.read_parquet(V/'fundamental_v2_pit_fields.parquet')
        cls.calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet('data/normalized/pilot_2019_2025/trading_calendar.parquet').query('is_open').trade_date)).sort_values()
    def test_next_market_session(self):
        a=pd.Series(pd.to_datetime(['2020-01-03','2020-01-04','2020-01-06','2025-12-31']))
        got=available_dates(a,self.calendar)
        self.assertEqual(got.iloc[0],pd.Timestamp('2020-01-06'))
        self.assertEqual(got.iloc[1],pd.Timestamp('2020-01-06'))
        self.assertEqual(got.iloc[2],pd.Timestamp('2020-01-07'))
        self.assertTrue(pd.isna(got.iloc[3]))
    def test_announcement_gate_and_revision(self):
        x=self.events[(self.events.ticker=="000552.SZ") & self.events.report_period.eq("2020-06-30") & self.events.field.eq("revenue")]
        self.assertTrue(select_asof(x,'2020-08-20').empty)
        self.assertAlmostEqual(select_asof(x,'2020-08-21').value.iloc[0],1890595326.27)
        self.assertAlmostEqual(select_asof(x,'2021-08-24').value.iloc[0],1890595326.27)
        self.assertAlmostEqual(select_asof(x,'2021-08-25').value.iloc[0],1895633668.53)
    def test_unknown_revision_blocks_stale_value(self):
        x=self.events[(self.events.ticker=="000552.SZ") & self.events.report_period.eq("2020-06-30") & self.events.field.eq("cash")]
        self.assertTrue(pd.notna(select_asof(x,'2021-08-24').value.iloc[0]))
        self.assertTrue(pd.isna(select_asof(x,'2021-08-25').value.iloc[0]))
        self.assertEqual(select_asof(x,'2021-08-25').verification_status.iloc[0],'version_uncertain')
    def test_four_recovered_annual_versions(self):
        for ticker,period in [('000688.SZ','2020-12-31'),('000937.SZ','2020-12-31'),('000937.SZ','2021-12-31'),('002114.SZ','2020-12-31')]:
            x=self.events[(self.events.ticker==ticker) & self.events.report_period.eq(period) & self.events.field.eq('revenue')].sort_values('announcement_date')
            self.assertEqual(len(x),2)
            first,second=x.iloc[0],x.iloc[1]
            self.assertTrue(select_asof(x,first.announcement_date).empty)
            self.assertEqual(select_asof(x,second.announcement_date).version_id.iloc[0],first.version_id)
            self.assertEqual(select_asof(x,second.available_from).version_id.iloc[0],second.version_id)
    def test_2025_fy_and_warmup(self):
        self.assertFalse(self.events.report_period.eq('2025-12-31').any())
        self.assertTrue(self.events.warmup.equals(self.events.report_period.lt('2020-01-01')))
        self.assertTrue(select_asof(self.events,'2020-01-02').warmup.all())
    def test_unverified_never_filled(self):
        self.assertTrue(self.events.value.notna().equals(self.events.verification_status.eq('verified')))
    def test_deterministic_order(self):
        shuffled=self.events.sample(frac=1,random_state=42)
        for date in ['2020-01-02','2021-08-24','2021-08-25','2025-12-31']:
            pd.testing.assert_frame_equal(select_asof(self.events,date),select_asof(shuffled,date))
    def test_calendar_and_listing(self):
        self.assertTrue(self.events.available_from.equals(available_dates(self.events.announcement_date,self.calendar)))
        pool=pd.read_parquet(V.parent/'stock_pool.parquet').set_index('ticker')
        self.assertTrue((self.events.report_period>=pd.to_datetime(self.events.ticker.map(pool.list_date))).all())
    def test_same_session_two_announcements(self):
        x=pd.DataFrame({'ticker':['T','T'],'report_period':pd.to_datetime(['2019-12-31']*2),
            'field':['roe']*2,'value':[.1,.2],'version_id':['a','b'],
            'announcement_date':pd.to_datetime(['2020-01-03','2020-01-04'])})
        x['available_from']=available_dates(x.announcement_date,self.calendar)
        self.assertTrue(select_asof(x,'2020-01-03').empty)
        self.assertEqual(select_asof(x.iloc[::-1],'2020-01-06').value.iloc[0],.2)
    def test_exact_source_and_no_future_events(self):
        for day in ['2020-01-02','2021-05-06','2023-04-03','2025-12-31']:
            latest=select_asof(self.events,day)
            self.assertFalse(latest.duplicated(KEYS).any())
            self.assertTrue((latest.announcement_date<pd.Timestamp(day)).all())
            self.assertTrue((latest.available_from<=pd.Timestamp(day)).all())
            self.assertTrue(latest[latest.value.notna()][['source_path','source_sha256','source_page']].notna().all().all())
if __name__=='__main__':unittest.main(verbosity=2)

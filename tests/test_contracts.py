import unittest
from pathlib import Path
import pandas as pd
from feeder24.pipeline import date_parse,meter_time,local_time,clock_delta,validate_window
class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path('data/test');cls.metadata=pd.read_csv('data/feeders.csv');cls.tables={}
        for n in ['meter_readings','weather','trip_log','shedding_log']:
            d=pd.read_csv(folder/(n+'.csv'));cls.tables[n]=d[d.window_id==0].drop(columns='window_id')
        d=pd.read_csv(folder/'task_b_rows.csv');cls.b=d[d.window_id==0].copy();cls.b['date']=pd.to_datetime(cls.b.date)
        d=pd.read_csv(folder/'task_a_rows.csv');cls.a=d[d.window_id==0].copy()
        d=pd.read_csv(folder/'station_supply.csv');cls.s=d[d.window_id==0].copy()
    def test_mixed_iso_and_dayfirst_dates(self):
        actual=date_parse(pd.Series(['2026-07-08','08/07/2026']));self.assertEqual(actual.iloc[0],actual.iloc[1])
    def test_mixed_utc_meter_formats(self):
        actual=meter_time(pd.Series(['2026-07-01 19:00:00','2026-07-01T19:00:00Z']));self.assertEqual(actual.iloc[0],actual.iloc[1]);self.assertEqual(actual.iloc[0].hour,0)
    def test_mixed_local_timezone_formats(self):
        actual=local_time(pd.Series(['2026-07-08 00:00','2026-07-08T00:00:00+05:00']));self.assertEqual(actual.iloc[0],actual.iloc[1])
    def test_clock_seconds_and_midnight(self):
        actual=clock_delta(pd.Series(['12:00','12:00:00','24:00']));self.assertEqual(actual.iloc[0],actual.iloc[1]);self.assertEqual(actual.iloc[2],pd.Timedelta(days=1))
    def test_real_window_contract(self):self.assertEqual(validate_window(self.b,self.a,self.tables,self.s,self.metadata),pd.Timestamp('2026-07-08'))
    def test_future_meter_rejected_before_feature_allocation(self):
        tables={k:v.copy() for k,v in self.tables.items()};tables['meter_readings'].iloc[0,tables['meter_readings'].columns.get_loc('ts')]='2030-01-01 00:00:00'
        with self.assertRaisesRegex(ValueError,'seven days'):validate_window(self.b,self.a,tables,self.s,self.metadata)
    def test_future_trip_start_rejected(self):
        tables={k:v.copy() for k,v in self.tables.items()}
        tables['trip_log'].loc[tables['trip_log'].index[0],'trip_time']='2026-07-08 05:00'
        with self.assertRaisesRegex(ValueError,'Outage history'):
            validate_window(self.b,self.a,tables,self.s,self.metadata)

    def test_off_grid_weather_rejected(self):
        tables={k:v.copy() for k,v in self.tables.items()}
        wx=tables['weather']
        wx.loc[wx.index[-1],'ts_local']='2026-07-08 23:30'
        with self.assertRaisesRegex(ValueError,'forecast-weather'):
            validate_window(self.b,self.a,tables,self.s,self.metadata)

    def test_negative_supply_rejected(self):
        s=self.s.copy();s.iloc[0,s.columns.get_loc('available_mw')]=-1
        with self.assertRaisesRegex(ValueError,'nonnegative'):validate_window(self.b,self.a,self.tables,s,self.metadata)
    def test_bad_supply_hour_rejected(self):
        s=self.s.copy();s.iloc[0,s.columns.get_loc('hour')]=24
        with self.assertRaisesRegex(ValueError,'24 unique'):validate_window(self.b,self.a,self.tables,s,self.metadata)
if __name__=='__main__':unittest.main()

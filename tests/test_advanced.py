"""Causality and seven-day feature-window checks for richer feature engineering."""
import tempfile,shutil
from pathlib import Path
import pandas as pd
import numpy as np
from feeder24.advanced_features import prepare,RICH_FEATURES
from feeder24.pipeline import read,X

def new_release_features(m,day):
    from feeder24.advanced_features import block_features
    from feeder24.analog_demand import enrich_matches
    matched=enrich_matches(m)
    blocks,_=block_features(m)
    return (matched.loc[matched.date==day,['feeder_id','hour','matched_load']].reset_index(drop=True),
            blocks[blocks.date==day].reset_index(drop=True))

def main():
    original=pd.read_parquet('cache/features.parquet');day=pd.Timestamp('2026-05-15');begin=day-pd.Timedelta(days=7)
    with tempfile.TemporaryDirectory(dir='cache') as tmp:
        tmp=Path(tmp)
        for name in ['weather','shedding_log','trip_log','meter_readings']:shutil.copy(Path('data/train')/(name+'.csv'),tmp/(name+'.csv'))
        raw=read(tmp/'meter_readings.csv');ts=pd.to_datetime(raw.ts)+pd.Timedelta(hours=5)
        raw.loc[ts>=day,['load','voltage_kv']]=[999999,0]
        raw.to_csv(tmp/'meter_readings.csv',index=False)
        # Future trip starts/restorations must not leak back into recency/duration features.
        trips=read(tmp/'trip_log.csv');future=pd.to_datetime(trips.trip_time)>=day
        trips.loc[future,'restored_time']='2027-01-01 00:00'
        trips.to_csv(tmp/'trip_log.csv',index=False)
        changed,_=prepare('data',tmp)
        left=X(original[original.date==day],RICH_FEATURES).reset_index(drop=True)
        right=X(changed[changed.date==day],RICH_FEATURES).reset_index(drop=True)
        pd.testing.assert_frame_equal(left,right)
        for lhs,rhs in zip(new_release_features(original,day),new_release_features(changed,day)):
            pd.testing.assert_frame_equal(lhs,rhs)
        # Same target-day features after deleting meters/weather older than the test window.
        raw=read('data/train/meter_readings.csv');ts=pd.to_datetime(raw.ts)+pd.Timedelta(hours=5)
        raw=raw[(ts>=begin)&(ts<day)];raw.to_csv(tmp/'meter_readings.csv',index=False)
        weather=read('data/train/weather.csv');wt=pd.to_datetime(weather.ts_local)
        weather=weather[(wt>=begin)&(wt<day+pd.Timedelta(days=1))];weather.to_csv(tmp/'weather.csv',index=False)
        # Keep only logs intersecting the history, including an ongoing outage at its boundary.
        trips=read('data/train/trip_log.csv');st=pd.to_datetime(trips.trip_time);en=pd.to_datetime(trips.restored_time)
        trips[(st<day)&(en>=begin)].to_csv(tmp/'trip_log.csv',index=False)
        sheds=read('data/train/shedding_log.csv');dt=pd.to_datetime(sheds.date,dayfirst=True)
        sheds[(dt>=begin-pd.Timedelta(days=1))&(dt<day)].to_csv(tmp/'shedding_log.csv',index=False)
        short,_=prepare('data',tmp)
        for lhs,rhs in zip(new_release_features(original,day),new_release_features(short,day)):
            pd.testing.assert_frame_equal(lhs,rhs)
        right=X(short[short.date==day],RICH_FEATURES).reset_index(drop=True)
        pd.testing.assert_frame_equal(left,right)
    print('PASS: future meter/trip mutations do not affect target features; seven-day histories reproduce full-history features.')
if __name__=='__main__':main()

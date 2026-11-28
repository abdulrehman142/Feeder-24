"""Additional midnight-safe features. All historical windows are capped at seven days."""
from pathlib import Path
import numpy as np
import pandas as pd
from .pipeline import clean, read, FEATURES,WX,CAT,local_time
EXTRA=['voltage_min_1d','voltage_std_1d','low_voltage_1d','load_std_1d','stress_1d','ramp_1d','load_mean_3d','load_mean_7d','load_max_7d','outage_3d','outage_7d','stress_7d','voltage_trend','load_trend','hours_since_trip','hours_since_restore','trip_duration_mean7','trip_duration_max7','station_trips_7d','block_trips_7d','temperature_change','daily_temp_max','daily_rain_sum','daily_wind_max','lag_spread','lag_trend','working_industrial']
RICH_FEATURES=FEATURES+EXTRA

def enrich(m,root,folder,window=None,tables=None):
    m=m.sort_values(['feeder_id','time']).copy()
    m['low_v']=((m.voltage_kv>5)&(m.voltage_kv<10.6)).astype(float)
    m['stress']=np.maximum(m.clean_load/m.capacity_mw-.8,0)
    m['ramp']=m.groupby('feeder_id').clean_load.diff().abs()
    daily=m.groupby(['feeder_id','date'],as_index=False).agg(voltage_min_1d=('voltage_kv',lambda s:s.where(s>5).min()),voltage_std_1d=('voltage_kv',lambda s:s.where(s>5).std()),low_voltage_1d=('low_v','sum'),load_std_1d=('clean_load','std'),stress_1d=('stress','sum'),ramp_1d=('ramp','max'),raw_mean=('clean_load','mean'),raw_max=('clean_load','max'),raw_outage=('outage','mean'),raw_voltage=('voltage_kv','mean'),raw_temp=('temp_c','mean'))
    g=daily.groupby('feeder_id',sort=False)
    for name,src,days,agg in [('load_mean_3d','raw_mean',3,'mean'),('load_mean_7d','raw_mean',7,'mean'),('load_max_7d','raw_max',7,'max'),('outage_3d','raw_outage',3,'mean'),('outage_7d','raw_outage',7,'mean'),('stress_7d','stress_1d',7,'sum')]:
        daily[name]=g[src].transform(lambda s:getattr(s.rolling(days,min_periods=1),agg)())
    daily['voltage_trend']=daily.raw_voltage-g.raw_voltage.transform(lambda s:s.rolling(7,min_periods=1).mean())
    daily['load_trend']=daily.raw_mean/daily.load_mean_7d.clip(lower=.1)
    # All daily features are shifted by one day and are constant within the next target day.
    daily['date']+=pd.Timedelta(days=1)
    cols=['feeder_id','date']+EXTRA[:14]+['raw_temp']
    m=m.merge(daily[cols],on=['feeder_id','date'],how='left')
    tr=read(Path(folder)/'trip_log.csv') if tables is None else tables['trip_log'].copy()
    if window is not None and 'window_id' in tr:tr=tr[tr.window_id==window]
    tr=tr.copy();tr['start']=local_time(tr.trip_time);tr['end']=local_time(tr.restored_time)
    records=[]
    for f,gf in m.groupby('feeder_id',sort=False):
        events=tr[tr.feeder_id==f].sort_values('start')
        for day in gf.date.unique():
            day=pd.Timestamp(day);past=events[(events.start<day)&(events.start>=day-pd.Timedelta(days=7))]
            done=past[(past.end<=day)&(past.end>past.start)]
            duration=(done.end-done.start).dt.total_seconds()/3600
            latest=past.start.max();restored=done.end.max()
            records.append({'feeder_id':f,'date':day,'hours_since_trip':min(168,(day-latest).total_seconds()/3600) if pd.notna(latest) else 168,'hours_since_restore':min(168,(day-restored).total_seconds()/3600) if pd.notna(restored) else 168,'trip_duration_mean7':duration.mean(),'trip_duration_max7':duration.max(),**{f'bt{k}':int((past.start.dt.hour//6==k).sum()) for k in range(4)}})
    m=m.merge(pd.DataFrame(records),on=['feeder_id','date'],how='left')
    station=m.drop_duplicates(['feeder_id','date']).groupby(['grid_station','date']).trips_7d.sum().rename('station_trips_7d').reset_index()
    m=m.merge(station,on=['grid_station','date'],how='left')
    m['block_trips_7d']=np.choose((m.hour//6).to_numpy(),[m[f'bt{k}'].to_numpy() for k in range(4)])
    daywx=m.drop_duplicates(['date','hour']).groupby('date').agg(daily_temp_max=('temp_c','max'),daily_rain_sum=('rain_mm','sum'),daily_wind_max=('wind_kmh','max')).reset_index()
    m=m.merge(daywx,on='date',how='left');m['temperature_change']=m.temp_c-m.raw_temp
    lags=[f'lag_{d}d' for d in range(1,8)];m['lag_spread']=m[lags].std(axis=1)
    m['lag_trend']=m.lag_1d-m.hour_median7
    m['working_industrial']=((m.category=='industrial')&(m.weekday<5)).astype(int)
    return m

def prepare(root,folder,window=None,tables=None):
    m,audit=clean(root,folder,window,tables=tables);return enrich(m,root,folder,window,tables=tables),audit

def a_frame(m,labels,rich=True):
    from .pipeline import trip_frame
    z=trip_frame(m,labels)
    if not rich:return z
    d=m.assign(block=m.hour//6)
    agg={c:('mean' if c in ['block_trips_7d','temperature_change','lag_spread','lag_trend'] else 'first') for c in EXTRA}
    e=d.groupby(['feeder_id','date','block'],as_index=False).agg(agg)
    return z.merge(e,on=['feeder_id','date','block'],how='left',validate='one_to_one')


def block_features(m):
    keyed=m.assign(block=m.hour//6)
    keys=['feeder_id','date','block']
    g=keyed.groupby(keys,sort=False)
    b=g.agg(max_temp=('temp_c','max'),max_wind=('wind_kmh','max'),max_rain=('rain_mm','max'),
            expected_peak=('utilization','max'),vmin=('voltage_kv','min'),vmean=('voltage_kv','mean'),
            high_load=('clean_load','max'),valid=('clean_load','count')).sort_index()
    segments=b.groupby(level=['feeder_id','block'])
    added=['max_temp','max_wind','max_rain','expected_peak']
    for col in ['vmin','vmean','high_load','valid']:
        for days in [1,7]:
            name=f'prior_{col}_{days}'
            b[name]=segments[col].transform(lambda s:s.shift(1).rolling(days,min_periods=1).mean())
            added.append(name)
    return b[added].reset_index(),added

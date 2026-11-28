"""FEEDER-24: midnight-safe training and window-isolated inference. No external data."""
from pathlib import Path
import argparse, json, time, warnings, pickle
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore', category=RuntimeWarning)
SEED=20261128
CAT=['feeder_id','grid_station','category','loss_band']
WX=['temp_c','humidity','wind_kmh','rain_mm','cloud_pct']

def read(p): return pd.read_csv(p)
def date_parse(series):
    text=series.astype(str).str.strip()
    iso=text.str.match(r'^\d{4}-\d{2}-\d{2}$')
    result=pd.Series(pd.NaT,index=series.index,dtype='datetime64[ns]')
    result.loc[iso]=pd.to_datetime(text.loc[iso],format='%Y-%m-%d')
    result.loc[~iso]=pd.to_datetime(text.loc[~iso],format='mixed',dayfirst=True)
    return result

def meter_time(series):
    return pd.to_datetime(series,format='mixed',utc=True).dt.tz_convert('Asia/Karachi').dt.tz_localize(None)

def local_time(series):
    text=series.astype(str).str.strip()
    aware=text.str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$',case=False,regex=True)
    result=pd.Series(pd.NaT,index=series.index,dtype='datetime64[ns]')
    result.loc[aware]=pd.to_datetime(text.loc[aware],format='mixed',utc=True).dt.tz_convert('Asia/Karachi').dt.tz_localize(None)
    result.loc[~aware]=pd.to_datetime(text.loc[~aware],format='mixed')
    return result

def clock_delta(series):
    text=series.astype(str).str.strip()
    text=text.where(text.str.count(':')==2,text+':00')
    return pd.to_timedelta(text)

def clean(root, folder, window=None,tables=None):
    root,folder=Path(root),Path(folder)
    meta=read(root/'feeders.csv'); cal=read(root/'calendar.csv'); cal['date']=pd.to_datetime(cal.date)
    tables={n:read(folder/(n+'.csv')) for n in ['meter_readings','weather','shedding_log','trip_log']} if tables is None else tables
    if window is not None:
        tables={n:(d[d.window_id==window].drop(columns='window_id') if 'window_id' in d else d.copy()) for n,d in tables.items()}
    m=tables['meter_readings']; w=tables['weather']; sh=tables['shedding_log']; tr=tables['trip_log']
    m['time']=meter_time(m.ts).dt.floor('h')
    w['time']=local_time(w.ts_local)
    duplicate_weather=int(w.duplicated('time').sum())
    for col in WX:w[col]=pd.to_numeric(w[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    w=w.groupby('time',as_index=False)[WX].median()
    for col in ['load','voltage_kv']:m[col]=pd.to_numeric(m[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    stats={'duplicate_weather':duplicate_weather,'raw_rows':len(m),'duplicate_keys':int(m.duplicated(['feeder_id','time']).sum()),'kw_rows':int((m.load>100).sum()),'negative_loads':int((m.load<0).sum())}
    stats['kw_by_feeder']=m.loc[m.load>100].groupby('feeder_id').agg(rows=('load','size'),start=('time','min'),end=('time','max')).astype(str).to_dict('index')
    m.loc[m.load>100,'load']/=1000
    m=m.groupby(['feeder_id','time'],as_index=False)[['load','voltage_kv']].median()
    begin=min(t for t in [w.time.min(),m.time.min()] if pd.notna(t)).floor('D')
    finish=max(t for t in [w.time.max(),m.time.max()] if pd.notna(t)).floor('D')+pd.Timedelta(hours=23)
    times=pd.date_range(begin,finish,freq='h')
    grid=pd.MultiIndex.from_product([meta.feeder_id,times],names=['feeder_id','time']).to_frame(index=False)
    m=grid.merge(m,how='left',on=['feeder_id','time']).merge(meta,on='feeder_id')
    # A fixed, unambiguous magnitude rule is applied identically to all splits/windows.
    m['date']=m.time.dt.floor('D'); m['hour']=m.time.dt.hour
    m['active']=m.time>=pd.to_datetime(m.commissioned)
    stats['missing_active_readings']=int((m.active & m.load.isna()).sum())
    intervals=[]
    if len(sh):
        base=date_parse(sh.date)
        starts=base+clock_delta(sh.start_time); ends=base+clock_delta(sh.end_time)
        ends=ends.where(ends>starts,ends+pd.Timedelta(days=1))
        intervals.extend(zip(sh.feeder_id,starts,ends,['scheduled']*len(sh)))
    if len(tr):
        tr=tr.copy();tr['start']=local_time(tr.trip_time); tr['end']=local_time(tr.restored_time)
        intervals.extend(zip(tr.feeder_id,tr.start,tr.end,['trip']*len(tr)))
    flags={f:np.zeros(len(times),bool) for f in meta.feeder_id}
    pickup={f:np.zeros(len(times),bool) for f in meta.feeder_id}
    bad=0
    for f,s,e,kind in intervals:
        if pd.isna(s) or f not in flags:
            raise ValueError('Outage logs require a known feeder and a start time.')
        if pd.isna(e):
            # An open trip has no observed restoration or pickup yet.
            if kind != 'trip':
                raise ValueError('Scheduled outages require an end time.')
            e=times[-1]+pd.Timedelta(hours=1)
        if e<=s: bad+=1;continue
        # Any overlap excludes target; restoration and next hour excluded as pickup/typing buffer.
        lo=max(0,int((s.floor('h')-times[0]).total_seconds()//3600))
        hi=min(len(times),int(np.ceil((e-times[0]).total_seconds()/3600)))
        if hi>lo: flags[f][lo:hi]=True
        j=int((e.floor('h')-times[0]).total_seconds()//3600)
        if j+2>0 and j<len(times):
            pickup[f][max(0,j):min(len(times),j+2)]=True
    m['outage']=np.concatenate([flags[f] for f in meta.feeder_id])
    m['pickup']=np.concatenate([pickup[f] for f in meta.feeder_id])
    m['clean_load']=m.load.where(m.active & ~m.outage & ~m.pickup & (m.load>0) & (m.voltage_kv>5))
    stats.update(invalid_intervals=bad,outage_hours=int(m.outage.sum()),pickup_mask_hours=int(m.pickup.sum()),clean_targets=int(m.clean_load.notna().sum()),zero_unlogged=int(((m.load==0)&~m.outage&m.active).sum()))
    m=m.merge(w[['time']+WX],on='time',how='left').merge(cal,on='date',how='left')
    # Features at hour h of target day use at least 24h lags: no recursive target-day observations.
    g=m.groupby('feeder_id',sort=False)
    lagcols=[]
    for day in range(1,8):
        name=f'lag_{day}d';m[name]=g.clean_load.shift(24*day);lagcols.append(name)
    m['hour_median7']=m[lagcols].median(axis=1)
    m['hour_mean7']=m[lagcols].mean(axis=1)
    m['hour_count7']=m[lagcols].count(axis=1)
    # Seven-day history only; missing historical targets remain missing, never imputed as labels.
    daily=m.groupby(['feeder_id','date']).agg(day_mean=('clean_load','mean'),day_max=('clean_load','max'),day_voltage=('voltage_kv','mean'),day_outage=('outage','mean'),day_missing=('load',lambda x:x.isna().mean())).reset_index()
    daily['date']+=pd.Timedelta(days=1)
    m=m.merge(daily,on=['feeder_id','date'],how='left')
    m['baseline']=m.hour_median7.fillna(m.day_mean).fillna(m.capacity_mw*.4)
    m['weekday']=m.date.dt.dayofweek;m['month']=m.date.dt.month
    m['doy_sin']=np.sin(2*np.pi*m.date.dt.dayofyear/365.25);m['doy_cos']=np.cos(2*np.pi*m.date.dt.dayofyear/365.25)
    m['hour_sin']=np.sin(2*np.pi*m.hour/24);m['hour_cos']=np.cos(2*np.pi*m.hour/24)
    m['utilization']=m.baseline/m.capacity_mw
    m['age_heat']=m.transformer_age_years*np.maximum(m.temp_c-30,0)
    # Trip starts from logs; rolling windows end at midnight, independent of target labels.
    counts=pd.DataFrame(0,index=pd.MultiIndex.from_product([meta.feeder_id,pd.date_range(times.min().floor('D'),times.max().floor('D'))],names=['feeder_id','date']),columns=['trip_starts']).reset_index()
    if len(tr):
        c=tr.assign(date=tr.start.dt.floor('D')).groupby(['feeder_id','date']).size().rename('n').reset_index()
        counts=counts.merge(c,how='left',on=['feeder_id','date']);counts['trip_starts']=counts.n.fillna(0);counts=counts.drop(columns='n')
    for k in [1,3,7]:
        counts[f'trips_{k}d']=counts.groupby('feeder_id').trip_starts.transform(lambda s:s.shift(1).rolling(k,min_periods=1).sum())
    m=m.merge(counts.drop(columns='trip_starts'),on=['feeder_id','date'],how='left')
    return m,stats

FEATURES=CAT+['critical','capacity_mw','transformer_age_years','priority_weight','hour','weekday','month','is_holiday','ramadan','doy_sin','doy_cos','hour_sin','hour_cos','utilization','age_heat']+WX+[f'lag_{d}d' for d in range(1,8)]+['hour_median7','hour_mean7','hour_count7','day_mean','day_max','day_voltage','day_outage','day_missing','baseline','trips_1d','trips_3d','trips_7d']

def X(d,features=FEATURES):
    x=d[features].copy()
    for c in CAT:x[c]=x[c].fillna('unknown').astype(str)
    for c in x.columns.difference(CAT):x[c]=pd.to_numeric(x[c],errors='coerce').fillna(-999)
    return x

def trip_frame(m,labels):
    d=m.copy();d['block']=d.hour//6
    ag={c:('mean' if c in WX+['baseline','utilization','age_heat'] else 'first') for c in FEATURES if c!='hour'}
    z=d.groupby(['feeder_id','date','block'],as_index=False).agg({c:a for c,a in ag.items() if c not in ['feeder_id']})
    z['hour']=z.block*6+2.5
    labels=labels.copy();labels['date']=pd.to_datetime(labels.date)
    return labels.merge(z,on=['feeder_id','date','block'],how='left',validate='many_to_one')

def model(kind,iterations=500):
    from catboost import CatBoostRegressor,CatBoostClassifier
    cls=CatBoostClassifier if kind=='a' else CatBoostRegressor
    return cls(iterations=iterations,depth=6,learning_rate=.06,loss_function='Logloss' if kind=='a' else 'RMSE',cat_features=CAT,random_seed=SEED,thread_count=4,verbose=False,allow_writing_files=False,l2_leaf_reg=6)

def metrics(y,p,kind,threshold=.2):
    from sklearn.metrics import roc_auc_score,f1_score,mean_squared_error,r2_score
    if kind=='a':return {'auc':float(roc_auc_score(y,p)),'f1':float(f1_score(y,p>=threshold,zero_division=0)),'positives':int(np.sum(y)),'n':len(y)}
    return {'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),'n':len(y)}

def train(root,out):
    start=time.time();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    m,audit=clean(root,Path(root)/'train');labels=read(Path(root)/'train/task_a_labels.csv');a=trip_frame(m,labels)
    b=m[m.clean_load.notna() & (m.date>=m.date.min()+pd.Timedelta(days=7))].copy()
    a=a[a.date>=m.date.min()+pd.Timedelta(days=7)].copy()
    audit['trip_prevalence']=float(a.trip.mean());audit['complaints_by_trip']=a.groupby('trip').complaints_24h.agg(['mean','median','max']).to_dict()
    audit['train_dates']=[str(m.date.min()),str(m.date.max())]
    results=[];dev_y=[];dev_p=[];chosen_b=[]
    # Two development blocks, then a single untouched June block. All feeders stay together.
    for name,lo,hi in [('march','2026-03-01','2026-04-01'),('may','2026-05-01','2026-06-01'),('june_final','2026-06-01','2026-07-01')]:
        tr_a=a[a.date<lo];va=a[(a.date>=lo)&(a.date<hi)]
        tr_b=b[b.date<lo];vb=b[(b.date>=lo)&(b.date<hi)]
        print('FOLD',name,'A',len(tr_a),len(va),'B',len(tr_b),len(vb),flush=True)
        ma=model('a');ma.fit(X(tr_a),tr_a.trip)
        pa=ma.predict_proba(X(va))[:,1]
        if name!='june_final':dev_y.extend(va.trip);dev_p.extend(pa)
        if name=='june_final':
            from sklearn.metrics import f1_score
            threshold=float(max(np.linspace(.03,.5,95),key=lambda t:f1_score(dev_y,np.array(dev_p)>=t)))
        else:threshold=.2
        result={'fold':name,'a':metrics(va.trip,pa,'a',threshold)}
        if name=='march':
            from sklearn.metrics import roc_auc_score
            result['complaints_alone_auc']=float(roc_auc_score(va.trip,va.complaints_24h))
        preds={'history':vb.baseline.to_numpy()}
        for kind in ['direct','residual']:
            mb=model('b'); target=tr_b.clean_load-(tr_b.baseline if kind=='residual' else 0)
            mb.fit(X(tr_b),target)
            preds[kind]=np.maximum(0,mb.predict(X(vb))+(vb.baseline if kind=='residual' else 0))
        for key,p in preds.items():result[key]=metrics(vb.clean_load,p,'b')
        if name!='june_final':chosen_b.append({k:v['rmse'] for k,v in result.items() if k in preds})
        else:
            selected=min(chosen_b[0],key=lambda k:np.mean([r[k] for r in chosen_b]))
            result['selected_before_final']=selected
            hold=vb[['feeder_id','date','hour','grid_station','capacity_mw','priority_weight','critical','clean_load','baseline']].copy()
            hold['prediction']=np.asarray(preds[selected]);hold.to_csv(out/'holdout_predictions.csv',index=False)
            pd.DataFrame({'trip':va.trip,'prob':pa,'date':va.date}).to_csv(out/'holdout_trip_predictions.csv',index=False)
        results.append(result);print(json.dumps(result),flush=True)
    # Freeze selection and cutoff, then refit all historical data without test scores.
    ma=model('a');ma.fit(X(a),a.trip)
    if selected!='history':
        mb=model('b');mb.fit(X(b),b.clean_load-(b.baseline if selected=='residual' else 0))
    else:mb=None
    artifact={'a':ma,'b':mb,'b_kind':selected,'threshold':threshold,'features':FEATURES,'seed':SEED}
    with (out/'models.pkl').open('wb') as f:pickle.dump(artifact,f)
    result={'audit':audit,'folds':results,'threshold':threshold,'b_selected':selected,'training_seconds':time.time()-start}
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print('TRAIN COMPLETE',result['training_seconds'],flush=True)
    return result

def validate_window(br,ar,tables,supply,metadata):
    if br.empty or ar.empty:raise ValueError('Each window needs demand and trip rows.')
    if br.date.nunique()!=1 or ar.date.nunique()!=1:raise ValueError('A window must have exactly one target day.')
    cutoff=pd.Timestamp(br.date.iloc[0]);begin=cutoff-pd.Timedelta(days=7)
    if set(br.feeder_id)!=set(metadata.feeder_id):raise ValueError('Each window must include all known feeders.')
    if br.duplicated(['feeder_id','hour']).any() or not br.hour.isin(range(24)).all() or not br.groupby('feeder_id').hour.nunique().eq(24).all():raise ValueError('Every feeder needs 24 unique target hours.')
    if ar.duplicated(['feeder_id','block']).any() or set(ar.feeder_id)!=set(br.feeder_id) or not ar.block.isin(range(4)).all() or not ar.groupby('feeder_id').block.nunique().eq(4).all():raise ValueError('Every feeder needs four unique trip blocks.')
    if pd.to_datetime(ar.date).min()!=cutoff:raise ValueError('Trip and demand rows must have the same target day.')
    raw=tables['meter_readings'];time=meter_time(raw.ts)
    if not ((time>=begin)&(time<cutoff)).all():raise ValueError('Meter timestamps must stay within the seven days before the target day.')
    trip_starts=local_time(tables['trip_log'].trip_time)
    schedules=tables['shedding_log']
    shed_starts=date_parse(schedules.date)+clock_delta(schedules.start_time)
    if not trip_starts.lt(cutoff).all() or not shed_starts.lt(cutoff).all():
        raise ValueError('Outage history must start before the target day.')
    wx=local_time(tables['weather'].ts_local)
    if not ((wx>=begin)&(wx<cutoff+pd.Timedelta(days=1))).all():raise ValueError('Weather timestamps must stay within this window.')
    if 'source' in tables['weather'] and not tables['weather'].loc[wx>=cutoff,'source'].eq('forecast').all():raise ValueError('Target-day weather must be forecast data.')
    if set(wx[wx>=cutoff])!=set(pd.date_range(cutoff,periods=24,freq='h')):raise ValueError('The target day needs 24 forecast-weather hours.')
    if not supply.hour.isin(range(24)).all() or pd.to_datetime(supply.date).nunique()!=1 or pd.to_datetime(supply.date).min()!=cutoff or set(supply.grid_station)!=set(metadata.grid_station) or supply.duplicated(['grid_station','hour']).any() or not supply.groupby('grid_station').hour.nunique().eq(24).all():raise ValueError('Every station needs 24 unique supply hours.')
    available=pd.to_numeric(supply.available_mw,errors='coerce')
    if not np.isfinite(available).all() or (available<0).any():raise ValueError('Station supply must be finite and nonnegative.')
    return cutoff

def predict(root,folder,models,out,margin=None):
    from .optimizer import plan,SOLVER_LOG
    SOLVER_LOG.clear()
    start=time.time();root=Path(root);folder=Path(folder);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    from .serialization import load_artifact
    artifact=load_artifact(models)
    advanced=artifact.get('version')==2
    if margin is None:
        margin_path=Path(models).parent.parent/'margin/selection.json'
        margin=float(json.loads(margin_path.read_text())['margin']) if advanced and margin_path.exists() else (.03 if advanced else .08)
    ra=read(folder/'task_a_rows.csv');rb=read(folder/'task_b_rows.csv');supply=read(folder/'station_supply.csv')
    aa=[];bb=[];cc=[];audits={}
    input_tables={n:read(folder/(n+'.csv')) for n in ['meter_readings','weather','shedding_log','trip_log']}
    grouped={n:d.groupby('window_id',sort=False) for n,d in input_tables.items()}
    metadata=read(root/'feeders.csv')
    if ra.row_id.duplicated().any() or rb.row_id.duplicated().any():raise ValueError('Row IDs must be unique.')
    for wid in sorted(rb.window_id.unique()):
        window_tables={n:(g.get_group(wid) if wid in g.groups else input_tables[n].iloc[:0]).drop(columns='window_id') for n,g in grouped.items()}
        ar=ra[ra.window_id==wid];br=rb[rb.window_id==wid].copy();br['date']=pd.to_datetime(br.date)
        cutoff=validate_window(br,ar,window_tables,supply[supply.window_id==wid],metadata)
        if advanced:
            from .advanced_features import prepare,a_frame
            m,audit=prepare(root,folder,wid,tables=window_tables)
        else:m,audit=clean(root,folder,wid,tables=window_tables)
        history=m[m.date<cutoff]
        audit['history_missing_fraction']=float(history.load.isna().mean())
        audit['history_clean_fraction']=float(history.clean_load.notna().mean())
        audits[str(wid)]=audit
        if m.loc[m.date<cutoff,'time'].max()>=cutoff:raise ValueError('Bad history boundary')
        # Feature builder uses only t-24h or earlier; enforce supplied target-day meter/log exclusion.
        raw=window_tables['meter_readings']
        assert (meter_time(raw.ts)<cutoff).all(),'Target meters present'
        az=a_frame(m,ar) if advanced else trip_frame(m,ar);bz=br.merge(m,on=['feeder_id','date','hour'],how='left',validate='one_to_one')
        if artifact.get('block_history'):
            from .advanced_features import block_features
            block_history,_=block_features(m)
            az=az.merge(block_history,on=['feeder_id','date','block'],how='left',validate='one_to_one')
        if artifact.get('analog_history'):
            from .analog_demand import enrich_matches
            analog=enrich_matches(m)
            bz=bz.merge(analog[['feeder_id','date','hour','matched_load']],on=['feeder_id','date','hour'],how='left',validate='one_to_one')
        prob=artifact['a'].predict_proba(az if advanced else X(az))[:,1]
        aa.append(pd.DataFrame({'row_id':ar.row_id.to_numpy(),'trip_prob':prob,'trip_flag':(prob>=artifact['threshold']).astype(int)}))
        if advanced:p=artifact['b'].predict(bz)
        else:p=bz.baseline.to_numpy() if artifact['b'] is None else artifact['b'].predict(X(bz))+(bz.baseline.to_numpy() if artifact['b_kind']=='residual' else 0)
        bz['demand_mw']=np.maximum(0,p)
        bb.append(bz[['row_id','demand_mw']]);cc.append(plan(bz,supply[supply.window_id==wid],margin))
        print('predicted window',wid,flush=True)
    outputs={'a':pd.concat(aa),'b':pd.concat(bb),'c':pd.concat(cc)}
    for key,d in outputs.items():
        expected=ra if key=='a' else rb
        assert len(d)==len(expected) and d.row_id.is_unique and set(d.row_id)==set(expected.row_id)
        d=d.set_index('row_id').loc[expected.row_id].reset_index()
        outputs[key]=d
        assert np.isfinite(d.select_dtypes('number')).all().all()
        if key=='a':
            assert d.trip_prob.between(0,1).all() and d.trip_flag.isin([0,1]).all()
        elif key=='b':assert (d.demand_mw>=0).all()
        else:
            assert d.shed.isin([0,1]).all()
            meta=read(root/'feeders.csv')
            check=rb.merge(d,on='row_id').merge(meta,on='feeder_id')
            assert not ((check.critical==1)&(check.shed==1)).any()
        d.to_csv(out/f'submission_{key}.csv',index=False)
    import hashlib
    (out/'model_info.json').write_text(json.dumps({'sha256':hashlib.sha256(Path(models).read_bytes()).hexdigest(),'margin':margin,'selection':artifact.get('official_selection',artifact.get('benchmark_selection',artifact.get('selection',{})))},indent=2))
    (out/'inference_audit.json').write_text(json.dumps({'windows':audits,'seconds':time.time()-start,'margin':margin,'solver_runs':SOLVER_LOG},indent=2))
    return outputs

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','predict']);p.add_argument('--data',default='data');p.add_argument('--folder');p.add_argument('--output',default='artifacts');p.add_argument('--models',default='releases/final_submission/models.pkl');p.add_argument('--margin',type=float,default=None);args=p.parse_args()
    if args.command=='train':train(args.data,args.output)
    else:predict(args.data,args.folder or str(Path(args.data)/'test'),args.models,args.output,args.margin)

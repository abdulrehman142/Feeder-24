"""Post-training verification; final-block metrics are diagnostics, never selection inputs."""
from pathlib import Path
import argparse,json,pickle
import numpy as np
import pandas as pd
from .pipeline import clean,trip_frame,read,X,FEATURES,CAT,WX,metrics
from .optimizer import replay,solve_station,greedy

def run(root,out):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.linear_model import LogisticRegression
    root=Path(root);out=Path(out)
    m,_=clean(root,root/'train');a=trip_frame(m,read(root/'train/task_a_labels.csv'))
    feats=CAT+['critical','capacity_mw','transformer_age_years','priority_weight','hour','weekday','ramadan']+WX+['utilization','trips_1d','trips_3d','trips_7d']
    train=a[(a.date<'2026-06-01')&(a.date>=m.date.min()+pd.Timedelta(days=7))];hold=a[a.date>='2026-06-01']
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),CAT),('numeric',StandardScaler(),[c for c in feats if c not in CAT])])
    lr=make_pipeline(prep,LogisticRegression(max_iter=500,C=.5))
    lr.fit(X(train,feats),train.trip);p=lr.predict_proba(X(hold,feats))[:,1]
    # Fixed threshold for baseline only; baseline is not eligible for replacing selected model.
    result={'logistic_final':metrics(hold.trip,p,'a',.1),'constant_final_auc':.5}
    # Point-in-time invariance: changing the target day's meter observations cannot change features.
    # Rebuild from a temporary folder and compare target-day feature matrices exactly.
    import tempfile,shutil
    target=pd.Timestamp('2026-05-15')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name in ['weather','shedding_log','trip_log','meter_readings']:shutil.copy(root/'train'/f'{name}.csv',tmp/f'{name}.csv')
        raw=read(tmp/'meter_readings.csv');t=pd.to_datetime(raw.ts)+pd.Timedelta(hours=5)
        raw.loc[t>=target,'load']=987654.;raw.loc[t>=target,'voltage_kv']=0;raw.to_csv(tmp/'meter_readings.csv',index=False)
        changed,_=clean(root,tmp)
        orig=X(m[m.date==target]).reset_index(drop=True);mut=X(changed[changed.date==target]).reset_index(drop=True)
        pd.testing.assert_frame_equal(orig,mut)
    result['future_meter_invariance']='passed'
    # Replay proxies: fully observed feeder-hours only are unavailable for most station-days.
    # Fill missing latent truth with forecast and label this as a diagnostic surrogate, NOT measured true cost.
    hp=read(out/'holdout_predictions.csv');meta=read(root/'feeders.csv')
    result['task_c_true_replay']='Not identifiable: training station supply and latent demand during outages are not provided.'
    # Station error quantiles from complete observed station-hours only (selection-biased).
    hp['error']=hp.clean_load-hp.prediction
    station=hp.groupby(['date','hour','grid_station']).agg(error=('error','sum'),pred=('prediction','sum'),n=('feeder_id','nunique')).reset_index()
    station=station.merge(meta.groupby('grid_station').size().rename('expected'),on='grid_station')
    station=station[station.n==station.expected]
    result['complete_station_hours']=len(station)
    result['station_relative_underprediction_quantiles']={str(q):float((station.error/station.pred).quantile(q)) for q in [.5,.9,.95,.99]}
    # Forecast-weather sensitivity: fixed perturbations, no tuning on final-block results.
    from .pipeline import model
    b=m[m.clean_load.notna() & (m.date>=m.date.min()+pd.Timedelta(days=7))]
    bt=b[b.date<'2026-06-01'];bv=b[b.date>='2026-06-01']
    mb=model('b');mb.fit(X(bt),bt.clean_load)
    sensitivity={}
    for delta in [-2,0,2]:
        z=bv.copy();z['temp_c']+=delta
        z['age_heat']=z.transformer_age_years*np.maximum(z.temp_c-30,0)
        sensitivity[str(delta)]=metrics(z.clean_load,np.maximum(0,mb.predict(X(z))),'b')
    result['temperature_sensitivity_c']=sensitivity
    (out/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='artifacts');a=p.parse_args();run(a.data,a.output)

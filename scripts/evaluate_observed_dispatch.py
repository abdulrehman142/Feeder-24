"""Compare cost only at station-hours with complete observed clean demand."""
import numpy as np
import pandas as pd
from feeder24.optimizer import solve_station_compact, refine_plan
from dispatch_subset_candidate import subset_refinement

def costs(d,s,w,x):
    # Compute chronologically even when a preceding hour has missing truth.
    streak=np.zeros(len(w),int)
    count=np.zeros(len(w),int)
    results=[]
    for t,available in enumerate(s):
        off=x[:,t]
        draw=np.sum((1-off)*d[:,t]*(1+.12*np.minimum(streak,3)))
        unserved=d[:,t] @ w if draw>available+1e-9 else (d[:,t]*off) @ w
        results.append(unserved+15*((off*(count>=6)).sum()+(off*(streak>=2)).sum()))
        count+=off
        streak=(streak+1)*off
    return np.array(results)

def main(forecast_blend=False):
    forecast=pd.read_parquet('artifacts/final_evaluation/may_full_forecasts.parquet')
    if forecast_blend:
        from feeder24.analog_demand import feeder_weights
        ref=pd.read_parquet('runtime/analog_oof.parquet')
        weights=feeder_weights(ref[ref.date<'2026-05-01'])
        analog=pd.read_parquet('runtime/analog_may.parquet')
        forecast=forecast.merge(analog[['feeder_id','date','hour','candidate']],validate='one_to_one')
        forecast['candidate']=forecast.prediction+4*forecast.feeder_id.map(weights).fillna(0)*(forecast.candidate-forecast.prediction)
    selected=forecast[forecast.date.dt.day.isin([1,4,7,10,14,18,21,24,28,31])]
    rows=[]
    for (day,station),g in selected.groupby(['date','grid_station']):
        d=g.pivot(index='feeder_id',columns='hour',values='prediction')
        actual=g.pivot(index='feeder_id',columns='hour',values='clean_load').loc[d.index].to_numpy()
        meta=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[d.index]
        d=d.to_numpy()
        # Time-varying, artificial available capacity; no actual demand used to plan.
        supply=d.sum(axis=0)*(.87+.13*np.cos((np.arange(24)-4)*np.pi/12))
        w=meta.priority_weight.to_numpy()
        critical=meta.critical.to_numpy()
        initial=solve_station_compact(d,supply,w,critical,.03)
        old=refine_plan(d,supply,w,critical,initial,.03)
        if forecast_blend:
            nd=g.pivot(index='feeder_id',columns='hour',values='candidate').loc[meta.index].to_numpy()
            new=refine_plan(nd,supply,w,critical,solve_station_compact(nd,supply,w,critical,.03),.03)
        else:
            new=subset_refinement(d,supply,w,critical,old,.03)
        for method,x in [('existing',old),('candidate',new)]:
            cost=costs(actual,supply,w,x)
            rows.append(dict(day=day,station=station,method=method,observed_hours=np.isfinite(cost).sum(),
                             cost=np.nansum(cost),nominal=costs(d,supply,w,x).sum()))
    frame=pd.DataFrame(rows)
    output='reports/forecast_dispatch.csv' if forecast_blend else 'reports/observed_dispatch.csv'
    frame.to_csv(output,index=False)
    print(frame.groupby('method')[['observed_hours','cost','nominal']].sum())
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--forecast-blend',action='store_true')
    main(p.parse_args().forecast_blend)

"""Synthetic robustness tests. Never used as competition ground truth or training data."""
from pathlib import Path
import json,time,pickle,sys
import numpy as np
import pandas as pd
from feeder24.pipeline import predict
from feeder24.serialization import load_artifact
from feeder24.advanced_features import a_frame
from feeder24.optimizer import replay
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runtime/stress';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261128

def generate():
    rng=np.random.default_rng(SEED);meta=pd.read_csv(ROOT/'data/feeders.csv')
    scenarios=['clean','missing_data','mixed_timestamps','scale_and_duplicates','extreme_weather','zero_supply','meter_change_and_jitter']
    tables={name:[] for name in ['meter_readings','weather','trip_log','shedding_log','task_a_rows','task_b_rows','station_supply']};truth=[];triptruth=[];row_a=0;row_b=0
    for window,scenario in enumerate(scenarios):
        target=pd.Timestamp('2026-08-05')+pd.Timedelta(days=window*10);times=pd.date_range(target-pd.Timedelta(days=7),periods=192,freq='h')
        hours=times.hour.to_numpy();temperature=31+5*np.sin((hours-9)*np.pi/12)+rng.normal(0,.5,len(times))
        for i,t in enumerate(times):
            temp=temperature[i]
            if scenario=='extreme_weather' and t>=target:temp+=12
            stamp=t.strftime('%Y-%m-%d %H:%M')+('+05:00' if scenario=='mixed_timestamps' and i%2 else '')
            tables['weather'].append({'window_id':window,'ts_local':stamp,'temp_c':temp,'humidity':70.,'wind_kmh':15. if scenario!='extreme_weather' else 65.,'rain_mm':0. if scenario!='extreme_weather' else 12.,'cloud_pct':30.,'source':'forecast' if t>=target else 'observed'})
        target_loads={}
        for fi,f in enumerate(meta.itertuples()):
            daily=.75+.25*np.sin((hours-11)*np.pi/12)
            load=np.maximum(.1,f.capacity_mw*(.42+.1*daily+.01*(temperature-30))*(1+rng.normal(0,.035,len(times))))
            outage=np.zeros(168,bool);pickup=np.zeros(168)
            if not f.critical:
                for day in range(7):
                    h=day*24+((fi+day)%15+5);outage[h:h+2]=True
                    if h+2<168:pickup[h+2]=.24
                    date=times[h].strftime('%Y-%m-%d' if scenario=='mixed_timestamps' and day%2 else '%d/%m/%Y')
                    start=times[h].strftime('%H:%M:%S' if day%2 else '%H:%M');end=times[h+2].strftime('%H:%M:%S' if day%2 else '%H:%M')
                    tables['shedding_log'].append({'window_id':window,'feeder_id':f.feeder_id,'date':date,'start_time':start,'end_time':end,'type':'scheduled'})
            if fi%8==0:
                h=12+fi;end=min(h+1,167);outage[h:end+1]=True
                tables['trip_log'].append({'window_id':window,'feeder_id':f.feeder_id,'trip_time':times[h].strftime('%Y-%m-%d %H:%M')+('+05:00' if scenario=='mixed_timestamps' else ''),'restored_time':times[end+1].strftime('%Y-%m-%d %H:%M'),'cause':'synthetic'})
            for i,t in enumerate(times[:168]):
                if scenario=='missing_data' and rng.random()<.2:continue
                observed=0. if outage[i] else load[i]*(1+pickup[i]);voltage=0. if outage[i] else 10.85
                if scenario=='missing_data' and rng.random()<.1:voltage=np.nan
                if scenario=='scale_and_duplicates' and i%3==0:observed*=1000
                if scenario=='meter_change_and_jitter':
                    if i>=84: observed*=1000
                    if i%11==0: voltage=4.5
                    t=t+pd.Timedelta(minutes=i%13)
                stamp=(t-pd.Timedelta(hours=5)).strftime('%Y-%m-%d %H:%M:%S')+('Z' if scenario=='mixed_timestamps' and i%2 else '')
                row={'window_id':window,'feeder_id':f.feeder_id,'ts':stamp,'load':observed,'voltage_kv':voltage};tables['meter_readings'].append(row)
                if scenario=='scale_and_duplicates' and i%19==0:tables['meter_readings'].append(dict(row))
            target_loads[f.feeder_id]=load[-24:]
            for h,value in enumerate(load[-24:]):
                tables['task_b_rows'].append({'row_id':row_b,'window_id':window,'feeder_id':f.feeder_id,'date':target.strftime('%Y-%m-%d'),'hour':h})
                truth.append({'row_id':row_b,'demand_mw':value,'scenario':scenario});row_b+=1
            for block in range(4):
                tables['task_a_rows'].append({'row_id':row_a,'window_id':window,'feeder_id':f.feeder_id,'date':target.strftime('%Y-%m-%d'),'block':block,'complaints_24h':int(rng.poisson(2))})
                triptruth.append({'row_id':row_a,'trip':int(rng.random()<.08+.003*f.transformer_age_years),'scenario':scenario});row_a+=1
        for station,g in meta.groupby('grid_station'):
            demand=sum(target_loads[f] for f in g.feeder_id)
            for h,value in enumerate(demand):tables['station_supply'].append({'window_id':window,'grid_station':station,'date':target.strftime('%Y-%m-%d'),'hour':h,'available_mw':0. if scenario=='zero_supply' else value*.82})
    folder=OUT/'input';folder.mkdir(exist_ok=True)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)
    pd.DataFrame(truth).to_csv(OUT/'synthetic_demand_truth.csv',index=False);pd.DataFrame(triptruth).to_csv(OUT/'synthetic_trip_truth.csv',index=False)
    return folder,scenarios

def main():
    from sklearn.metrics import mean_squared_error,r2_score,roc_auc_score,f1_score
    start=time.time();folder,scenarios=generate();model=ROOT/'releases/final_submission/models.pkl'
    if not model.exists():model=ROOT/'artifacts/history/model_comparison/models.pkl'
    outputs=predict(ROOT/'data',folder,model,OUT/'predictions',margin=.03)
    b=pd.read_csv(folder/'task_b_rows.csv').merge(outputs['b'],on='row_id').merge(pd.read_csv(OUT/'synthetic_demand_truth.csv'),on='row_id',suffixes=('_pred','_true')).merge(outputs['c'],on='row_id').merge(pd.read_csv(ROOT/'data/feeders.csv'),on='feeder_id')
    a=outputs['a'].merge(pd.read_csv(OUT/'synthetic_trip_truth.csv'),on='row_id');supply=pd.read_csv(folder/'station_supply.csv')
    report={'synthetic_only':True,'used_for_training':False,'scenarios':[],'generated_rows':{'classification':len(a),'demand':len(b)},'model_contracts':{}}
    for scenario,g in b.groupby('scenario'):
        aa=a[a.scenario==scenario];cost=0.;overloads=0
        for (wid,station),sg in g.groupby(['window_id','grid_station']):
            fs=sorted(sg.feeder_id.unique());true=sg.pivot(index='feeder_id',columns='hour',values='demand_mw_true').loc[fs].to_numpy();shed=sg.pivot(index='feeder_id',columns='hour',values='shed').loc[fs].to_numpy();meta=sg.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs]
            supply_values=supply[(supply.window_id==wid)&(supply.grid_station==station)].sort_values('hour').available_mw.to_numpy()
            replayed=replay(true,supply_values,meta.priority_weight.to_numpy(),meta.critical.to_numpy(),shed);cost+=replayed['cost'];overloads+=replayed['overload_hours']
        assert not ((g.critical==1)&(g.shed==1)).any()
        assert np.isfinite(g.demand_mw_pred).all() and (g.demand_mw_pred>=0).all()
        assert aa.trip_prob.between(0,1).all()
        report['scenarios'].append({'name':scenario,'roc_auc':float(roc_auc_score(aa.trip,aa.trip_prob)),'f1':float(f1_score(aa.trip,aa.trip_flag,zero_division=0)),'rmse_mw':float(np.sqrt(mean_squared_error(g.demand_mw_true,g.demand_mw_pred))),'r2':float(r2_score(g.demand_mw_true,g.demand_mw_pred)),'total_replay_cost':cost,'overload_station_hours':overloads,'critical_shed':0})
    # A large feature-level robustness batch, deliberately separate from labeled evaluation.
    from feeder24.advanced_features import RICH_FEATURES
    cache=pd.read_parquet(ROOT/'cache/features.parquet');rng=np.random.default_rng(SEED)
    artifact=load_artifact(model)
    if artifact.get('analog_history'):
        from feeder24.analog_demand import enrich_matches
        cache=enrich_matches(cache)
    if artifact.get('block_history'):
        from feeder24.advanced_features import block_features
        blocks,_=block_features(cache)
        cache=cache.assign(block=cache.hour//6).merge(blocks,on=['feeder_id','date','block'],validate='many_to_one')
    matrix=cache.sample(n=100000,replace=True,random_state=SEED).reset_index(drop=True)
    for col in ['temp_c','humidity','wind_kmh','lag_1d','day_voltage']:
        mask=rng.random(len(matrix))<.08;matrix.loc[mask,col]=np.nan
    matrix['temp_c']+=rng.normal(0,3,len(matrix));matrix['humidity']=(matrix.humidity+rng.normal(0,5,len(matrix))).clip(0,100)
    t=time.time();prob=artifact['a'].predict_proba(matrix)[:,1];demand=artifact['b'].predict(matrix)
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all();assert np.isfinite(demand).all() and (demand>=0).all()
    report['model_contracts']={'synthetic_perturbation_rows':100000,'finite_nonnegative_demand':True,'valid_probabilities':True,'seconds':time.time()-t}
    report['seconds']=time.time()-start;(ROOT/'reports/stress_tests.json').write_text(json.dumps(report,indent=2))
    import mlflow
    mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db'));mlflow.set_experiment('FEEDER24 — Synthetic stress QA — Not official test scores')
    for scenario in report['scenarios']:
        with mlflow.start_run(run_name=scenario['name']):
            mlflow.set_tags({'data_origin':'synthetic','used_for_training':'false','not_official_test_score':'true'})
            mlflow.log_metrics({k:v for k,v in scenario.items() if isinstance(v,(float,int))});mlflow.log_dict(report['model_contracts'],'large_batch_contracts.json')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

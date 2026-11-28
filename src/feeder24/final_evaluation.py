"""Fresh, broad temporal backtest using official metrics only.
Every scored day is later than the corresponding fit cutoff. Test labels are unavailable.
"""
from pathlib import Path
import json,time,pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,f1_score,mean_squared_error,r2_score
from .advanced_features import a_frame,RICH_FEATURES
from .pipeline import read
from .experiments import best_threshold,config
from .experiment_models import Member,Ensemble
OUT=Path('artifacts/final_evaluation');SEED=int(config().get('seed',20261128))
MONTHS=config().get('final_evaluation',{}).get('months',['2025-08-01','2025-10-01','2025-12-01','2026-02-01','2026-04-01','2026-06-01'])
SPECS={'a':[
 {'name':'logistic','label':'Logistic Regression','backend':'linear','rich':True},
 {'name':'xgboost','label':'XGBoost','backend':'xgb','rich':True,'iterations':650,'depth':6},
 {'name':'lgb_rich','label':'LightGBM','backend':'lgb','rich':True,'iterations':700,'leaves':23},
 {'name':'cat_rich','label':'CatBoost','backend':'cat','rich':True,'iterations':650,'depth':6},
 {'name':'cat_original','label':'CatBoost original features','backend':'cat','rich':False,'iterations':500,'depth':6}],
 'b':[
 {'name':'linear','label':'Linear Regression','backend':'linear','rich':True},
 {'name':'xgboost','label':'XGBoost','backend':'xgb','rich':True,'iterations':650,'depth':6},
 {'name':'lgb_direct','label':'LightGBM','backend':'lgb','rich':True,'iterations':900,'leaves':31},
 {'name':'cat_rich','label':'CatBoost','backend':'cat','rich':True,'iterations':700,'depth':7},
 {'name':'lgb_residual','label':'LightGBM residual component','backend':'lgb','rich':True,'iterations':900,'leaves':31,'residual':True}]}
ENSEMBLES={'a':(['cat_original','lgb_rich'],[.75,.25]),'b':(['cat_rich','lgb_residual','xgboost'],[.375,.375,.25])}

def official(task,y,p,flags=None,threshold=.1):
    if task=='a':return {'roc_auc':float(roc_auc_score(y,p)),'f1':float(f1_score(y,flags if flags is not None else p>=threshold,zero_division=0))}
    return {'rmse_mw':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p))}

def main():
    import mlflow
    mlflow.set_tracking_uri('sqlite:///'+str(Path('mlflow.db').resolve()));mlflow.set_experiment('FEEDER24 — Final comparison — Official metrics')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'oof').mkdir(exist_ok=True)
    m=pd.read_parquet('cache/features.parquet');minimum=m.date.min()+pd.Timedelta(days=7)
    a=a_frame(m,read('data/train/task_a_labels.csv'));a=a[a.date>=minimum].reset_index(drop=True)
    b=m[m.clean_load.notna() & (m.date>=minimum)].reset_index(drop=True)
    data={'a':a,'b':b};predictions={task:{spec['name']:[] for spec in SPECS[task]} for task in ['a','b']}
    for task in ['a','b']:predictions[task]['ensemble']=[]
    status={'state':'running','phase':'fresh_official_backtest','current':'Preparing broad temporal backtest','folds':MONTHS,'completed_folds':0,'total_folds':len(MONTHS),'metrics':{'a':['ROC-AUC','F1'],'b':['RMSE','R²'],'c':['Total Replay Cost']},'final_experiment_id':None,'models':[],'test_labels_available':False}
    def save():
        p=OUT/'status.tmp';p.write_text(json.dumps(status,indent=2));p.replace(OUT/'status.json')
    with mlflow.start_run(run_name='Rolling backtest — fresh official evaluation') as parent:
        status['final_experiment_id']=parent.info.experiment_id;status['parent_run_id']=parent.info.run_id;save()
        mlflow.set_tags({'phase':'backtest_parent','protocol':'six full months, chronological, no test-score tuning','test_labels':'not supplied','threshold':'calibrated using past data only','previously_inspected_labels':'some periods previously inspected; no fresh untouched-holdout claim'})
        mlflow.log_dict({'months':MONTHS,'specs':SPECS,'ensembles':ENSEMBLES,'seed':SEED},'protocol.json')
        for number,start in enumerate(MONTHS):
            lo=pd.Timestamp(start);hi=lo+pd.offsets.MonthBegin(1)
            for task in ['a','b']:
                d=data[task];tr=d[d.date<lo];v=d[(d.date>=lo)&(d.date<hi)]
                ids=['feeder_id','date']+(['block','trip'] if task=='a' else ['hour','grid_station','capacity_mw','priority_weight','critical','clean_load'])
                calibration_y=None;calibration_p={};fold_p={}
                for spec in SPECS[task]:
                    name=spec['name'];status['current']=f'Task {task.upper()} · {spec["label"]} · {lo:%b %Y}';save();print(status['current'],flush=True);t=time.time()
                    if task=='a' and number==0:
                        cut=lo-pd.Timedelta(days=14);inner=tr[tr.date<cut];cal=tr[tr.date>=cut]
                        calibrator=Member(task,{**spec,'seed':SEED}).fit(inner);calibration_y=cal.trip.to_numpy();calibration_p[name]=calibrator.predict(cal)
                    member=Member(task,{**spec,'seed':SEED}).fit(tr);p=member.predict(v);fold_p[name]=p
                    z=v[ids].copy();z['prediction']=p;z['fold']=start
                    if task=='a':
                        if number==0:threshold=best_threshold(calibration_y,calibration_p[name])
                        else:
                            past=pd.concat(predictions[task][name],ignore_index=True);threshold=best_threshold(past.trip,past.prediction)
                        z['flag']=(p>=threshold).astype(int);z['threshold']=threshold
                    score=official(task,v.trip if task=='a' else v.clean_load,p,z.flag if task=='a' else None)
                    predictions[task][name].append(z)
                    with mlflow.start_run(run_name=f'{task.upper()} · {spec["label"]} · {lo:%b %Y}',nested=True):
                        mlflow.log_params({'task':task.upper(),'model':spec['label'],'fit_before':start,'train_rows':len(tr),'scored_rows':len(v),'seed':SEED})
                        mlflow.log_metrics(score);mlflow.set_tags({'phase':'out_of_time_fold','training_seconds':str(round(time.time()-t,2))})
                    print(score,flush=True)
                names,weights=ENSEMBLES[task];p=sum(w*fold_p[n] for n,w in zip(names,weights));z=v[ids].copy();z['prediction']=p;z['fold']=start
                if task=='a':
                    if number==0:threshold=best_threshold(calibration_y,sum(w*calibration_p[n] for n,w in zip(names,weights)))
                    else:
                        past=pd.concat(predictions[task]['ensemble'],ignore_index=True);threshold=best_threshold(past.trip,past.prediction)
                    z['flag']=(p>=threshold).astype(int);z['threshold']=threshold
                predictions[task]['ensemble'].append(z)
                for name,parts in predictions[task].items():
                    if parts:pd.concat(parts,ignore_index=True).to_parquet(OUT/'oof'/f'{task}_{name}.parquet',index=False)
            status['completed_folds']=number+1;save()
        summary=[];winners={}
        for task in ['a','b']:
            for name,parts in predictions[task].items():
                if name in ['cat_original','lgb_residual']:continue # component-only configurations
                z=pd.concat(parts,ignore_index=True);label='Boosted ensemble' if name=='ensemble' else next(s['label'] for s in SPECS[task] if s['name']==name)
                scores=official(task,z.trip if task=='a' else z.clean_load,z.prediction,z.flag if task=='a' else None)
                with mlflow.start_run(run_name=f'FINAL · Task {task.upper()} · {label}',nested=True) as run:
                    mlflow.log_params({'task':task.upper(),'model':label,'evaluation':'fresh six-month rolling backtest','scored_rows':len(z),'target_days':int(z.date.nunique()),'test_score':'unavailable: no test labels'})
                    mlflow.log_metrics(scores);mlflow.set_tag('phase','final_comparison');mlflow.log_artifact(str(OUT/'oof'/f'{task}_{name}.parquet'))
                    summary.append({'task':task,'name':name,'family':label,'run_id':run.info.run_id,'n':len(z),'days':int(z.date.nunique()),**scores})
            rows=[s for s in summary if s['task']==task]
            if task=='a':
                # No official aggregate weighting was supplied. Use both official metrics explicitly.
                highest_f1=max(r['f1'] for r in rows);eligible=[r for r in rows if r['f1']>=highest_f1*.98];winners[task]=max(eligible,key=lambda r:r['roc_auc'])
            else:winners[task]=min(rows,key=lambda r:r['rmse_mw'])
        for row in summary:mlflow.MlflowClient().set_tag(row['run_id'],'selected_final_model',str(winners[row['task']]['name']==row['name']).lower())
        (OUT/'selection.json').write_text(json.dumps({'winners':winners,'classification_rule':'Highest ROC-AUC among candidates within 2% of the best F1; no hidden weighting is invented.','regression_rule':'Lowest pooled out-of-time RMSE; R² also reported.'},indent=2))
        status.update(state='refitting',current='Fitting the final selected models',winners=winners);save()
        artifact={'version':2,'features':RICH_FEATURES,'official_selection':winners,'selection':winners}
        for task in ['a','b']:
            name=winners[task]['name'];lookup={s['name']:s for s in SPECS[task]}
            names,weights=ENSEMBLES[task] if name=='ensemble' else ([name],[1.])
            artifact[task]=Ensemble([Member(task,{**lookup[n],'seed':SEED}).fit(data[task]) for n in names],weights)
            if task=='a':
                z=pd.concat(predictions[task][name],ignore_index=True);artifact['threshold']=best_threshold(z.trip,z.prediction)
            else:
                full=m[(m.date>='2026-05-01')&(m.date<'2026-06-01')].copy();before=data[task][data[task].date<'2026-05-01']
                may=Ensemble([Member(task,{**lookup[n],'seed':SEED}).fit(before) for n in names],weights);full['prediction']=may.predict(full)
                full[['feeder_id','date','hour','grid_station','capacity_mw','priority_weight','critical','clean_load','prediction']].to_parquet(OUT/'may_full_forecasts.parquet',index=False)
                z=pd.concat(predictions[task][name],ignore_index=True);z[z.date<'2026-05-01'].to_parquet(OUT/'selected_b_oof.parquet',index=False)
        with open(OUT/'models.pkl','wb') as stream:pickle.dump(artifact,stream)
        with mlflow.start_run(run_name='FINAL · Task C · Pickup-aware dispatch optimizer',nested=True):
            mlflow.log_params({'task':'C','optimizer':'24-hour pickup-aware finite-state MILP','official_metric':'Total Replay Cost','measurement_status':'unavailable: true latent demand and historical supply not provided','scorer_scope':'six supplied rules; daily/run penalties interpreted as deliberate shedding'})
            mlflow.set_tag('phase','final_comparison');mlflow.set_tag('official_score_available','false')
        result={'winners':winners,'comparisons':summary,'final_experiment_id':status['final_experiment_id'],'parent_run_id':parent.info.run_id,'test_labels_available':False,'replay_score_available':False,'threshold':artifact['threshold'],'model_bytes':(OUT/'models.pkl').stat().st_size}
        (OUT/'results.json').write_text(json.dumps(result,indent=2));pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
        mlflow.log_artifact(str(OUT/'results.json'));mlflow.log_artifact(str(OUT/'models.pkl'))
        status.update(state='complete',current='Final official-metric backtest complete',winners=winners);save();print('COMPLETE',json.dumps(winners),flush=True)
if __name__=='__main__':main()

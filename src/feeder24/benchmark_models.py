"""Compare useful model families on identical temporal development blocks.
Reuses previously measured CatBoost/LightGBM OOF predictions; fits linear and XGBoost.
No June/test scores influence selection. Excluded families have no fabricated scores.
"""
from pathlib import Path
import json,time,pickle,hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,mean_squared_error
from .experiments import config,tracking,best_threshold
from .advanced_features import a_frame
from .pipeline import read,metrics
from .experiment_models import Member,Ensemble
OUT=Path('artifacts/history/model_comparison')
FAMILIES={'a':[('logistic','Logistic Regression','linear'),('xgboost','XGBoost','xgb')],'b':[('linear','Linear Regression','linear'),('xgboost','XGBoost','xgb')]}

def evaluate(task,z):
    if task=='a':
        calibration=z[z.fold!='may'];may=z[z.fold=='may'];threshold=best_threshold(calibration.trip,calibration.prediction)
        auc=float(np.mean([roc_auc_score(g.trip,g.prediction) for _,g in z.groupby('fold')]))
        score=metrics(may.trip,may.prediction,'a',threshold)
        return {'auc':auc,'f1':score['f1'],'may_auc':score['auc'],'threshold':threshold,'score':.5*(auc+score['f1'])}
    rmse=float(np.sqrt(mean_squared_error(z.clean_load,z.prediction)))
    return {'rmse':rmse,'score':-rmse}

def main():
    cfg=config();OUT.mkdir(parents=True,exist_ok=True);(OUT/'oof').mkdir(exist_ok=True)
    tracking_api=tracking();m=pd.read_parquet('cache/features.parquet');start=m.date.min()+pd.Timedelta(days=7)
    a=a_frame(m,read('data/train/task_a_labels.csv'));a=a[a.date>=start]
    b=m[(m.clean_load.notna())&(m.date>=start)]
    from .serialization import load_artifact
    previous=load_artifact('artifacts/history/optimized/models.pkl')
    all_rows=[];candidates={};configs={};folds=[];status={'state':'running','started_at':pd.Timestamp.now(tz='UTC').isoformat(),'models':[],'omitted':{'Random Forest':'Deferred: prioritize the strong boosted-tree families and fast linear baselines.','TabPFN':'Deferred: pretrained-weight eligibility/access and runtime are not justified for this deadline.'},'protocol':'Same four development blocks; cutoff calibrated on September/January/March and F1 evaluated in May. June is a previously seen audit, excluded from selection.'}
    def save():
        tmp=OUT/'status.tmp';tmp.write_text(json.dumps(status,indent=2));tmp.replace(OUT/'status.json')
    save()
    with tracking_api.start_run(run_name='requested-family-comparison') as parent:
        for task in ['a','b']:
            candidates[task]={};d=a if task=='a' else b
            # Known predictions originate from the earlier executed comparison, same data/features.
            for old,label in [('cat_rich','CatBoost'),('lgb_rich' if task=='a' else 'lgb_direct','LightGBM')]:
                z=pd.read_parquet(f'artifacts/history/optimized/oof/{task}_{old}.parquet')
                candidates[task][old]=z;configs[(task,old)]=next(c for c in cfg[f'{task}_candidates'] if c['name']==old)
                row={'task':task,'name':old,'family':label,'status':'complete','source':'previously measured OOF, same protocol','eligible':True,**evaluate(task,z)};all_rows.append(row)
            selection=previous['selection'][task];pieces=[pd.read_parquet(f'artifacts/history/optimized/oof/{task}_{n}.parquet') for n in selection['members']]
            z=pieces[0].copy();z['prediction']=sum(w*g.prediction.to_numpy() for w,g in zip(selection['weights'],pieces))
            candidates[task]['previous_ensemble']=z
            all_rows.append({'task':task,'name':'previous_ensemble','family':'Current ensemble','status':'complete','source':'previously measured component OOF','eligible':True,**evaluate(task,z)})
            status['models']=all_rows;save()
            for name,label,backend in FAMILIES[task]:
                spec={'name':name,'backend':backend,'rich':True,'iterations':650,'depth':6,'seed':cfg['seed']};configs[(task,name)]=spec;pieces=[]
                cached=OUT/'oof'/f'{task}_{name}.parquet';signature=hashlib.sha256((json.dumps(spec,sort_keys=True)+Path('cache/feature_metadata.json').read_text()).encode()).hexdigest()
                if cached.exists() and cached.with_suffix('.signature').exists() and cached.with_suffix('.signature').read_text()==signature:
                    pieces=[pd.read_parquet(cached)];print('REUSE',task,label,flush=True)
                else:
                    for fold in cfg['folds']:
                        tr=d[d.date<pd.Timestamp(fold['start'])];v=d[(d.date>=fold['start'])&(d.date<fold['end'])]
                        status['current']=f'{label} · Task {task.upper()} · {fold["name"]}';save();t=time.time();print('FIT',status['current'],len(tr),len(v),flush=True)
                        member=Member(task,spec).fit(tr);p=member.predict(v)
                        ids=['feeder_id','date']+(['block','trip'] if task=='a' else ['hour','grid_station','clean_load','capacity_mw','priority_weight','critical'])
                        z=v[ids].copy();z['prediction']=p;z['fold']=fold['name'];pieces.append(z)
                        score=metrics(v.trip if task=='a' else v.clean_load,p,task,.1)
                        with tracking_api.start_run(run_name=f'{task}-{name}-{fold["name"]}',nested=True) as run:
                            tracking_api.log_params({**spec,'task':task,'fold':fold['name'],'training_rows':len(tr),'validation_rows':len(v)});tracking_api.log_metrics({**score,'seconds':time.time()-t});tracking_api.set_tag('phase','development')
                            tracking_api.log_dict(member.importance(),'feature_importance.json');folds.append({'task':task,'family':label,'fold':fold['name'],'run_id':run.info.run_id,**score})
                        print(json.dumps(score),flush=True)
                z=pd.concat(pieces,ignore_index=True);z.to_parquet(cached,index=False);cached.with_suffix('.signature').write_text(signature);candidates[task][name]=z
                row={'task':task,'name':name,'family':label,'status':'complete','source':'executed on identical temporal blocks','eligible':True,**evaluate(task,z)};all_rows.append(row);status['models']=all_rows;save()
                with tracking_api.start_run(run_name=f'{task}-{name}-summary',nested=True):
                    tracking_api.log_metrics({k:v for k,v in row.items() if isinstance(v,(float,int))});tracking_api.set_tag('phase','selection')
        # Small, declared blend grid between XGBoost and the existing selected ensemble.
        winners={}
        for task in ['a','b']:
            old=candidates[task]['previous_ensemble'];new=candidates[task]['xgboost']
            for w in [.25,.5,.75]:
                z=old.copy();z['prediction']=(1-w)*old.prediction.to_numpy()+w*new.prediction.to_numpy();name=f'xgb_blend_{w}'
                candidates[task][name]=z;all_rows.append({'task':task,'name':name,'family':f'Ensemble + {int(w*100)}% XGBoost','status':'complete','source':'fixed OOF blend grid','eligible':True,**evaluate(task,z)})
            winners[task]=max((r for r in all_rows if r['task']==task),key=lambda r:r['score'])
        status.update(models=all_rows,winners=winners,state='refitting',current='Refitting development-selected winners');save()
        (OUT/'selection.json').write_text(json.dumps({'winners':winners,'june_used_for_selection':False},indent=2))
        artifact={'version':2,'threshold':winners['a']['threshold'],'selection':previous['selection'],'features':previous['features']};audit={}
        for task in ['a','b']:
            winner=winners[task];name=winner['name'];d=a if task=='a' else b
            def fitted(data,oldmodel=None):
                if name=='previous_ensemble':return oldmodel
                if name.startswith('xgb_blend_'):
                    weight=float(name.split('_')[-1]);return Ensemble([oldmodel,Member(task,configs[(task,'xgboost')]).fit(data)],[1-weight,weight])
                return Member(task,configs[(task,name)]).fit(data)
            # Audit selected model only, after the selection file is frozen.
            before=d[d.date<'2026-06-01'];v=d[(d.date>='2026-06-01')&(d.date<'2026-07-01')]
            if name=='previous_ensemble':
                audit[task]=json.load(open('artifacts/history/optimized/metrics.json'))['audit'][task]
            else:
                oldaudit=None
                if name.startswith('xgb_blend_'):
                    sel=previous['selection'][task];lookup={c['name']:c for c in cfg[f'{task}_candidates']};oldaudit=Ensemble([Member(task,lookup[n]).fit(before) for n in sel['members']],sel['weights'])
                chosen=fitted(before,oldaudit);audit[task]=metrics(v.trip if task=='a' else v.clean_load,chosen.predict(v),task,winner.get('threshold',.1))
            artifact[task]=previous[task] if name=='previous_ensemble' else fitted(d,previous[task])
            # Uniform prediction interface used by the inference pipeline.
            if isinstance(artifact[task],Member):artifact[task]=Ensemble([artifact[task]],[1.])
            if task=='b':
                reserve_inputs(m,b,winner,candidates[task][name],configs)
        artifact['benchmark_selection']=winners
        with open(OUT/'models.pkl','wb') as f:pickle.dump(artifact,f)
        result={'models':all_rows,'winners':winners,'audit':audit,'omitted':status['omitted'],'protocol':status['protocol'],'parent_run_id':parent.info.run_id,'model_bytes':(OUT/'models.pkl').stat().st_size}
        (OUT/'results.json').write_text(json.dumps(result,indent=2));pd.DataFrame(all_rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'fold_metrics.csv',index=False)
        for file in ['results.json','comparison.csv','selection.json','fold_metrics.csv','models.pkl']:tracking_api.log_artifact(str(OUT/file))
        status.update(state='complete',current='Comparison complete',models=all_rows,audit=audit);save();print('COMPLETE',json.dumps(winners),flush=True)
def reserve_inputs(m,b,winner,oof,configs=None):
    configs=configs or {('b','xgboost'):{'name':'xgboost','backend':'xgb','rich':True,'iterations':650,'depth':6,'seed':config()['seed']}}
    name=winner['name'];full=m[(m.date>='2026-05-01')&(m.date<'2026-06-01')].copy()
    old=pd.read_parquet('artifacts/history/optimized/may_full_forecasts.parquet')[['feeder_id','date','hour','prediction']].rename(columns={'prediction':'old_prediction'})
    full=full.merge(old,on=['feeder_id','date','hour'],validate='one_to_one')
    if name=='previous_ensemble':prediction=full.old_prediction.to_numpy()
    elif name.startswith('xgb_blend_'):
        w=float(name.split('_')[-1]);member=Member('b',configs[('b','xgboost')]).fit(b[b.date<'2026-05-01'])
        prediction=(1-w)*full.old_prediction.to_numpy()+w*member.predict(full)
    else:
        spec=configs.get(('b',name))
        if spec is None:spec=next(c for c in config()['b_candidates'] if c['name']==name)
        prediction=Member('b',spec).fit(b[b.date<'2026-05-01']).predict(full)
    full['prediction']=prediction
    full[['feeder_id','date','hour','grid_station','capacity_mw','priority_weight','critical','clean_load','prediction']].to_parquet(OUT/'may_full_forecasts.parquet',index=False)
    oof.to_parquet(OUT/'selected_b_oof.parquet',index=False)

if __name__=='__main__':main()

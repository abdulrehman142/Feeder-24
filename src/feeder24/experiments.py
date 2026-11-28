"""Tracked temporal experiment matrix. Candidate selection never reads June audit labels."""
from pathlib import Path
import argparse,json,pickle,time,hashlib,itertools,os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,roc_auc_score,mean_squared_error
from .pipeline import FEATURES,CAT,WX,read,metrics
from .advanced_features import prepare,a_frame,RICH_FEATURES
from .experiment_models import Member,Ensemble

def config():return json.loads(Path('params.yaml').read_text())
def tracking():
    import mlflow
    mlflow.set_tracking_uri('sqlite:///'+str(Path('mlflow.db').resolve()))
    mlflow.set_experiment('FEEDER24-temporal-comparison')
    return mlflow

def prep():
    Path('cache').mkdir(exist_ok=True)
    m,audit=prepare('data','data/train')
    m.to_parquet('cache/features.parquet',index=False)
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('data').rglob('*.csv')}
    Path('cache/feature_metadata.json').write_text(json.dumps({'audit':audit,'features':RICH_FEATURES,'sha256':hashes},indent=2))
    print('Prepared',len(m),'rows',len(RICH_FEATURES),'features',flush=True)

def best_threshold(y,p):
    # Fixed grid; calibrated on September/January/March only, before scoring May.
    return float(max(np.linspace(.01,.8,159),key=lambda t:f1_score(y,p>=t,zero_division=0)))

def compare():
    cfg=config();start=time.time();out=Path('artifacts/history/optimized');out.mkdir(parents=True,exist_ok=True)
    (out/'oof').mkdir(exist_ok=True);mlflow=tracking()
    m=pd.read_parquet('cache/features.parquet');minimum=m.date.min()+pd.Timedelta(days=7)
    a=a_frame(m,read('data/train/task_a_labels.csv'));a=a[a.date>=minimum].reset_index(drop=True)
    b=m[(m.clean_load.notna())&(m.date>=minimum)].reset_index(drop=True)
    frames={'a':a,'b':b};predictions={'a':{},'b':{}};fold_models={};rows=[]
    with mlflow.start_run(run_name='comparison-matrix') as parent:
        parent_id=parent.info.run_id
        mlflow.log_dict(cfg,'params.json');mlflow.log_artifact('cache/feature_metadata.json');mlflow.set_tag('selection','four development blocks; June audit excluded')
        for task in ['a','b']:
            for candidate in cfg[f'{task}_candidates']:
                name=candidate['name'];pieces=[]
                for fold in cfg['folds']:
                    d=frames[task];tr=d[d.date<pd.Timestamp(fold['start'])];v=d[(d.date>=pd.Timestamp(fold['start']))&(d.date<pd.Timestamp(fold['end']))]
                    print('FIT',task,name,fold['name'],len(tr),len(v),flush=True);t=time.time()
                    member=Member(task,{**candidate,'seed':cfg['seed']}).fit(tr);p=member.predict(v)
                    ids=['feeder_id','date']+(['block','trip'] if task=='a' else ['hour','clean_load','grid_station','capacity_mw','priority_weight','critical'])
                    piece=v[ids].copy();piece['prediction']=p;piece['fold']=fold['name'];pieces.append(piece)
                    met=metrics(v.trip if task=='a' else v.clean_load,p,task,threshold=.09)
                    with mlflow.start_run(run_name=f'{task}-{name}-{fold["name"]}',nested=True) as run:
                        mlflow.log_params({**candidate,'task':task,'fold':fold['name'],'train_rows':len(tr),'validation_rows':len(v),'seed':cfg['seed']})
                        mlflow.log_metrics({**met,'fit_seconds':time.time()-t});mlflow.log_dict(member.importance(),'feature_importance.json')
                        mlflow.set_tags({'phase':'development','complaints_excluded':'true'})
                        rows.append({'task':task,'candidate':name,'fold':fold['name'],'run_id':run.info.run_id,**met,'seconds':time.time()-t})
                    fold_models[(task,name,fold['name'])]=member
                    print('METRIC',task,name,fold['name'],json.dumps(met),flush=True)
                predictions[task][name]=pd.concat(pieces,ignore_index=True)
                predictions[task][name].to_parquet(out/'oof'/f'{task}_{name}.parquet',index=False)
        specs={};leaderboards={};selection={}
        for task in ['a','b']:
            pool=predictions[task];specs[task]={n:{'members':[n],'weights':[1.]} for n in pool}
            # Restrict ensemble search to CatBoost–LightGBM pairs to limit selection noise.
            originals=list(pool)
            for left,right in itertools.combinations(originals,2):
                if not ((left.startswith('cat') and right.startswith('lgb')) or (right.startswith('cat') and left.startswith('lgb'))):continue
                for weight in cfg['blend_weights']:
                    name=f'{left}_{weight:g}+{right}_{1-weight:g}'
                    z=pool[left].copy();z['prediction']=weight*z.prediction+(1-weight)*pool[right].prediction
                    pool[name]=z;specs[task][name]={'members':[left,right],'weights':[weight,1-weight]}
            rank=[]
            for name,z in pool.items():
                if task=='a':
                    cal=z[z.fold!='may'];hold=z[z.fold=='may'];th=best_threshold(cal.trip,cal.prediction)
                    mean_auc=float(np.mean([roc_auc_score(g.trip,g.prediction) for _,g in z.groupby('fold')]))
                    may=metrics(hold.trip,hold.prediction,'a',th)
                    item={'candidate':name,'mean_auc':mean_auc,'may_auc':may['auc'],'may_f1':may['f1'],'threshold':th,'selection_score':.5*(mean_auc+may['f1'])}
                else:
                    rmse=float(np.sqrt(mean_squared_error(z.clean_load,z.prediction)))
                    item={'candidate':name,'pooled_rmse':rmse,'mean_fold_rmse':float(np.mean([np.sqrt(mean_squared_error(g.clean_load,g.prediction)) for _,g in z.groupby('fold')])),'selection_score':-rmse}
                rank.append(item)
                with mlflow.start_run(run_name=f'{task}-selection-{name}',nested=True):
                    mlflow.log_params({'task':task,**{'members':specs[task][name]['members'],'weights':specs[task][name]['weights']}})
                    mlflow.log_metrics({k:v for k,v in item.items() if isinstance(v,(int,float))});mlflow.set_tags({'phase':'selection','june_used':'false'})
            rank.sort(key=lambda r:r['selection_score'],reverse=True);leaderboards[task]=rank;selection[task]={**rank[0],**specs[task][rank[0]['candidate']]}
            pd.DataFrame(rank).to_csv(out/f'leaderboard_{task}.csv',index=False)
            print('SELECTED',task,json.dumps(selection[task]),flush=True)
        # Persist frozen selection BEFORE consulting June, with an explicit audit provenance tag.
        selection['protocol']={'development':[f['name'] for f in cfg['folds']],'cutoff_calibration':'September/January/March','classification_objective':'equal weight mean development AUC and May F1','regression_objective':'pooled development RMSE','june_status':'previously inspected audit; never used for selection','parent_run_id':parent_id}
        (out/'selection.json').write_text(json.dumps(selection,indent=2))
        audit={};fitted={};baseline_audit={}
        for task in ['a','b']:
            d=frames[task];selected=selection[task]
            names=list(dict.fromkeys(selected['members']+['cat_original']))
            before=d[d.date<pd.Timestamp(cfg['audit_start'])];v=d[(d.date>=pd.Timestamp(cfg['audit_start']))&(d.date<pd.Timestamp(cfg['audit_end']))]
            configs={c['name']:{**c,'seed':cfg['seed']} for c in cfg[f'{task}_candidates']};audit_members={}
            for name in names:
                print('AUDIT FIT',task,name,flush=True);audit_members[name]=Member(task,configs[name]).fit(before)
            ensemble=Ensemble([audit_members[n] for n in selected['members']],selected['weights']);p=ensemble.predict(v)
            target=v.trip if task=='a' else v.clean_load
            audit[task]=metrics(target,p,task,selected.get('threshold',.09))
            baseline_audit[task]=metrics(target,audit_members['cat_original'].predict(v),task,.09)
            report=v[['feeder_id','date']+(['block','trip'] if task=='a' else ['hour','grid_station','clean_load'])].copy();report['prediction']=p;report['baseline_prediction']=audit_members['cat_original'].predict(v)
            report.to_parquet(out/f'audit_{task}.parquet',index=False)
            with mlflow.start_run(run_name=f'{task}-june-audit',nested=True):
                mlflow.log_metrics(audit[task]);mlflow.set_tags({'phase':'previously_seen_audit','selection_frozen':'true'});mlflow.log_dict(selected,'selected_configuration.json')
            # Full May forecast trajectories (including hours without usable target observations).
            if task=='b':
                fullmay=m[(m.date>='2026-05-01')&(m.date<'2026-06-01')].copy()
                maymodel=Ensemble([fold_models[('b',n,'may')] for n in selected['members']],selected['weights'])
                fullmay['prediction']=maymodel.predict(fullmay)
                fullmay[['feeder_id','date','hour','grid_station','capacity_mw','priority_weight','critical','clean_load','prediction']].to_parquet(out/'may_full_forecasts.parquet',index=False)
                chosen_oof=predictions['b'][selected['candidate']];chosen_oof.to_parquet(out/'selected_b_oof.parquet',index=False)
            print('FINAL FIT',task,selected['members'],flush=True)
            full_members=[Member(task,configs[n]).fit(d) for n in selected['members']]
            fitted[task]=Ensemble(full_members,selected['weights'])
        artifact={'version':2,'a':fitted['a'],'b':fitted['b'],'threshold':selection['a']['threshold'],'selection':selection,'features':RICH_FEATURES}
        with (out/'models.pkl').open('wb') as f:pickle.dump(artifact,f)
        result={'audit':audit,'baseline_audit':baseline_audit,'selection':selection,'comparison_seconds':time.time()-start,'model_bytes':(out/'models.pkl').stat().st_size}
        (out/'metrics.json').write_text(json.dumps(result,indent=2));pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False)
        mlflow.log_metrics({'comparison_seconds':result['comparison_seconds'],'model_bytes':result['model_bytes']})
        for f in ['selection.json','metrics.json','leaderboard_a.csv','leaderboard_b.csv','fold_metrics.csv','models.pkl']:mlflow.log_artifact(str(out/f))
        write_dvc_metrics(result)
        print('COMPLETE',json.dumps(result),flush=True)

def write_dvc_metrics(result):
    selected=result['selection']
    flat={'a_development_auc':selected['a']['mean_auc'],'a_may_f1':selected['a']['may_f1'],'a_threshold':selected['a']['threshold'],'b_development_rmse':selected['b']['pooled_rmse'],'a_june_audit_auc':result['audit']['a']['auc'],'a_june_audit_f1':result['audit']['a']['f1'],'b_june_audit_rmse':result['audit']['b']['rmse'],'model_bytes':result['model_bytes']}
    Path('reports/history/metrics_dvc.json').write_text(json.dumps(flat,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','compare']);args=p.parse_args();prep() if args.command=='prepare' else compare()

"""Recompute all-window dispatch from model forecasts; explicitly promote after checks.
A/B forecasts and their pinned model remain byte-identical. The previous release
is archived before any promotion. This script never uses leaderboard scores.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,time
import numpy as np,pandas as pd
from feeder24.optimizer import plan,replay,SOLVER_LOG
from check_outputs import check
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--promote',action='store_true');parser.add_argument('--desktop',action='store_true');args=parser.parse_args()
    source=ROOT/'outputs/reference';out=ROOT/'outputs/dispatch_candidate';out.mkdir(parents=True,exist_ok=True)
    before={name:digest(source/name) for name in ['submission_a.csv','submission_b.csv']}
    for p in source.iterdir():
        if p.is_file():shutil.copy2(p,out/p.name)
    info=json.loads((source/'model_info.json').read_text());margin=info['margin'];started=time.time()
    rows=pd.read_csv(ROOT/'data/test/task_b_rows.csv').merge(pd.read_csv(source/'submission_b.csv'),on='row_id',validate='one_to_one').merge(pd.read_csv(ROOT/'data/feeders.csv'),on='feeder_id',validate='many_to_one')
    supply=pd.read_csv(ROOT/'data/test/station_supply.csv')
    result=plan(rows,supply,margin=margin);result.to_csv(out/'submission_c.csv',index=False)
    check(ROOT/'data',out,ROOT/'reports/dispatch_candidate_checks.json')
    old=rows.merge(pd.read_csv(source/'submission_c.csv'),on='row_id',validate='one_to_one');new=rows.merge(result,on='row_id',validate='one_to_one')
    scores=[]
    for (date,station),g in old.groupby(['date','grid_station']):
        fs=sorted(g.feeder_id.unique());md=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs]
        d=g.pivot(index='feeder_id',columns='hour',values='demand_mw').loc[fs].to_numpy();s=supply[(supply.date==date)&(supply.grid_station==station)].sort_values('hour').available_mw.to_numpy()
        for method,v in [('previous',g),('compact',new[(new.date==date)&(new.grid_station==station)])]:
            x=v.pivot(index='feeder_id',columns='hour',values='shed').loc[fs].to_numpy()
            scores.append({'date':date,'station':station,'method':method,**replay(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),x)})
    summary=pd.DataFrame(scores);summary.to_csv(ROOT/'reports/all_window_dispatch_audit.csv',index=False)
    totals=summary.groupby('method')[['cost','overload_hours','critical_penalty']].sum().to_dict()
    dev=pd.read_csv(ROOT/'reports/dispatch_residual_audit.csv').groupby('method').cost.mean().to_dict()
    audit={'windows':int(rows.window_id.nunique()),'stations_per_window':5,'scope':'Forecast-based replay only; official hidden-demand cost unavailable. Development selection used synthetic supply and past residuals.','margin':margin,'seconds':time.time()-started,'all_window_forecast_totals':totals,'development_scenario_cost':dev,'ab_unchanged':all(digest(source/name)==value for name,value in before.items()),'solver_runs':SOLVER_LOG}
    (ROOT/'reports/dispatch_upgrade.json').write_text(json.dumps(audit,indent=2))
    assert audit['windows']==15 and audit['ab_unchanged']
    assert totals['critical_penalty']['compact']==0
    assert totals['cost']['compact']<totals['cost']['previous'],'Candidate did not improve aggregate forecast replay'
    assert dev['compact']<dev['original'],'Candidate did not improve development residual scenarios'
    if args.promote:
        archive=ROOT/'releases/submitted_v1';archive.mkdir(parents=True,exist_ok=True)
        for name in ['submission_a.csv','submission_b.csv','submission_c.csv','manifest.json','model_info.json','inference_audit.json']:
            p=ROOT/'releases/final_submission'/name
            if p.exists() and not (archive/name).exists():shutil.copy2(p,archive/name)
        info['dispatch']={'formulation':'compact_milp','source_sha256':digest(ROOT/'src/feeder24/optimizer.py'),'audit':'reports/dispatch_upgrade.json'}
        inference=json.loads((source/'inference_audit.json').read_text());inference['solver_runs']=SOLVER_LOG;inference['dispatch_seconds']=audit['seconds'];inference['dispatch_formulation']='compact_milp'
        for target in [source,ROOT/'releases/final_submission',ROOT/'releases/current/outputs/reference']:
            shutil.copy2(out/'submission_c.csv',target/'submission_c.csv')
            (target/'model_info.json').write_text(json.dumps(info,indent=2));(target/'inference_audit.json').write_text(json.dumps(inference,indent=2))
        manifest_path=ROOT/'releases/final_submission/manifest.json';manifest=json.loads(manifest_path.read_text());manifest['files']['submission_c.csv']=digest(source/'submission_c.csv');manifest['dispatch']=info['dispatch'];manifest['previous_submission']='releases/submitted_v1';manifest_path.write_text(json.dumps(manifest,indent=2))
        if args.desktop:shutil.copy2(source/'submission_c.csv',Path.home()/'Desktop/submission_c.csv')
        assert all(digest(source/name)==value for name,value in before.items())
    print(json.dumps({k:v for k,v in audit.items() if k!='solver_runs'},indent=2),flush=True)
if __name__=='__main__':main()

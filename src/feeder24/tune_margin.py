"""Reserve comparison in bootstrap scenarios, using development forecasts/errors only.
Supply is synthetic: no historical supply or latent-outage truth is available.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .optimizer import solve_station,replay,SOLVER_LOG
from .experiments import config,tracking

def main(comparison_dir="artifacts/model_comparison"):
    cfg=config();out=Path('artifacts/margin');out.mkdir(parents=True,exist_ok=True)
    selected=pd.read_parquet(Path(comparison_dir)/'selected_b_oof.parquet')
    meta=pd.read_csv('data/feeders.csv');expected=meta.groupby('grid_station').size()
    cal=selected[selected.fold!='may'].copy();cal['error']=cal.clean_load-cal.prediction
    group=cal.groupby(['date','hour','grid_station']).agg(error=('error','sum'),pred=('prediction','sum'),n=('feeder_id','nunique')).reset_index()
    group=group[group.n==group.grid_station.map(expected)];group['relative_error']=group.error/group.pred.clip(lower=.1)
    if len(group)<30:raise ValueError('Insufficient complete station hours for reserve calibration')
    full=pd.read_parquet(Path(comparison_dir)/'may_full_forecasts.parquet');full=full[full.date.isin(pd.to_datetime(['2026-05-08','2026-05-22']))]
    rows=[];rng=np.random.default_rng(cfg['seed']);start=time.time()
    for (date,station),g in full.groupby(['date','grid_station']):
        fs=sorted(g.feeder_id.unique());g=g.sort_values(['feeder_id','hour'])
        pred=g.pivot(index='feeder_id',columns='hour',values='prediction').loc[fs].to_numpy()
        md=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs];w=md.priority_weight.to_numpy();critical=md.critical.to_numpy()
        pool=group[group.grid_station==station].relative_error.to_numpy()
        if len(pool)<20:pool=group.relative_error.to_numpy()
        # Shared station multiplier preserves observed aggregate error; scenarios are diagnostic.
        shocks=rng.choice(pool,size=(12,24),replace=True)
        truth=np.maximum(0,pred[None,:,:]*(1+shocks[:,None,:]))
        for ratio in cfg['margin_scenarios']:
            supply=np.maximum(pred.sum(axis=0)*ratio,.01)
            for margin in cfg['margin_grid']:
                plan=solve_station(pred,supply,w,critical,margin=margin,seconds=.35)
                for i,real in enumerate(truth):
                    met=replay(real,supply,w,critical,plan)
                    rows.append({'date':str(date.date()),'station':station,'supply_ratio':ratio,'scenario':i,'margin':margin,**met})
        print('MARGIN',str(date.date()),station,flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'scenario_costs.csv',index=False)
    rank=r.groupby('margin').agg(mean_cost=('cost','mean'),mean_overload_hours=('overload_hours','mean'),worst_cost=('cost','max')).reset_index().sort_values('mean_cost')
    chosen=float(rank.iloc[0].margin);rank.to_csv(out/'comparison.csv',index=False)
    pivot=r.pivot(index=['date','station','supply_ratio','scenario'],columns='margin',values='cost')
    difference=pivot[chosen]-pivot[.08]
    days=difference.groupby(level=['date','station']).mean().to_numpy()
    boots=np.array([rng.choice(days,len(days),replace=True).mean() for _ in range(2000)])
    result={'margin':chosen,'baseline_margin':.08,'mean_cost':float(rank.iloc[0].mean_cost),'baseline_mean_cost':float(rank[rank.margin==.08].iloc[0].mean_cost),'paired_delta_vs_8pct':float(difference.mean()),'cluster_bootstrap_delta_95pct':[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],'complete_calibration_station_hours':len(group),'scenarios':len(pivot),'seconds':time.time()-start,'model_source':comparison_dir,'scope':'Synthetic supply and bootstrap development residuals; not actual Task C validation cost. June and test supply excluded.'}
    (out/'selection.json').write_text(json.dumps(result,indent=2))
    mlflow=tracking()
    with mlflow.start_run(run_name='reserve-scenario-comparison'):
        mlflow.log_params({'method':cfg['margin_method'],'grid':cfg['margin_grid'],'supply_ratios':cfg['margin_scenarios'],'seed':cfg['seed']})
        mlflow.log_metrics({k:v for k,v in result.items() if isinstance(v,(int,float))})
        mlflow.set_tag('not_true_task_c_score','true')
        for f in ['selection.json','comparison.csv','scenario_costs.csv']:mlflow.log_artifact(str(out/f))
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--comparison-dir',default='artifacts/model_comparison');args=p.parse_args();main(args.comparison_dir)

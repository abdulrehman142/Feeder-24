"""Development-only solver comparison; synthetic supply and past residual scenarios.
Not an official replay score. No leaderboard/test labels enter selection.
"""
import argparse,time
from pathlib import Path
import numpy as np,pandas as pd
from feeder24.optimizer import solve_station_finite_state,solve_station_compact,replay,SOLVER_LOG
from feeder24.optimizer import refine_plan
from dispatch_subset_candidate import subset_refinement
parser=argparse.ArgumentParser()
parser.add_argument('--confirmation',action='store_true')
confirm=parser.parse_args().confirmation
prefix='subset_confirmation' if confirm else 'subset_development'
root=Path(__file__).resolve().parents[1];start=time.time()
g=pd.read_parquet(root/'artifacts/final_evaluation/may_full_forecasts.parquet')
print(g.columns.tolist(),flush=True)
g=g[g.date.isin(pd.to_datetime((['2026-05-17','2026-05-30'] if confirm else ['2026-05-08','2026-05-22'])))]
oof=pd.read_parquet(root/'artifacts/final_evaluation/oof/b_ensemble.parquet')
oof=oof[oof.date<pd.Timestamp('2026-05-01')].copy();oof['error']=oof.clean_load-oof.prediction
counts=pd.read_csv(root/'data/feeders.csv').groupby('grid_station').size()
errors=oof.groupby(['date','hour','grid_station']).agg(error=('error','sum'),pred=('prediction','sum'),n=('feeder_id','nunique')).reset_index()
errors=errors[errors.n==errors.grid_station.map(counts)];errors['relative']=errors.error/errors.pred.clip(lower=.1)
r=[];scenarios=[];rng=np.random.default_rng(20261128)
for (date,station),v in g.groupby(['date','grid_station']):
 fs=sorted(v.feeder_id.unique());d=v.pivot(index='feeder_id',columns='hour',values='prediction').loc[fs].to_numpy();md=v.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs];w=md.priority_weight.to_numpy();c=md.critical.to_numpy()
 pool=errors[errors.grid_station==station].relative.to_numpy()
 if confirm:
  later=pd.read_parquet(root/'artifacts/final_evaluation/oof/b_ensemble.parquet')
  later=later[(later.date>=pd.Timestamp('2026-06-01'))&(later.grid_station==station)]
  q=later.groupby(['date','hour']).agg(n=('prediction','size'),actual=('clean_load','sum'),pred=('prediction','sum'))
  q=q[q.n==len(fs)];pool=(q.actual/q.pred-1).to_numpy()
 truth=np.maximum(0,d[None,:,:]*(1+rng.choice(pool,(24,24))[:,None,:]))
 for ratio in [.7,.85,1.]:
  supply=d.sum(axis=0)*ratio
  for name,solve in [('existing',False),('candidate',True)]:
   if not solve: x=refine_plan(d,supply,w,c,solve_station_compact(d,supply,w,c,margin=.03,seconds=2),.03)
   else: x=subset_refinement(d,supply,w,c,x,.03)
   row={'date':str(date),'station':station,'ratio':ratio,'method':name,**replay(d*1.03,supply,w,c,x),'gap':SOLVER_LOG[-1]['gap'],'seconds':SOLVER_LOG[-1]['seconds']};r.append(row)
   for i,real in enumerate(truth):scenarios.append({'date':str(date),'station':station,'ratio':ratio,'method':name,'scenario':i,**replay(real,supply,w,c,x)})
 print(date,station,flush=True)
pd.DataFrame(scenarios).to_csv(root/f'reports/{prefix}_residual_audit.csv',index=False)
pd.DataFrame(r).to_csv(root/f'reports/{prefix}_formulation_audit.csv',index=False)
print(pd.DataFrame(r).groupby('method')[['cost','gap','seconds']].mean().to_json(),flush=True)
print('seconds',time.time()-start,flush=True)

print('Residual scenario means',pd.DataFrame(scenarios).groupby('method')[['cost','overload_hours']].mean().to_json(),flush=True)

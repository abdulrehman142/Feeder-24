"""24h finite-state MILP, pickup-aware; independent exact replay implementation."""
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
import time
SOLVER_LOG=[]

def solve_station(demand, supply, weight, critical, margin=.08, seconds=2):
    started=time.time()
    n,T=demand.shape; D=demand*(1+margin)
    # For each feeder/hour: transitions from prior consecutive-shed state k=0..3,
    # with action 0=on, 1=off. State 3 is capped; daily count is separately exact.
    nv=n*T*8; z0=nv; slack0=nv+T; joint0=slack0+n; N=joint0+n*T
    def ix(f,t,k,a):return ((f*T+t)*4+k)*2+a
    c=np.zeros(N);lb=np.zeros(N);ub=np.ones(N);ub[slack0:joint0]=T
    rows=[];cols=[];vals=[];lower=[];upper=[]
    def add(pairs,lo,hi):
        r=len(lower)
        for j,v in pairs:rows.append(r);cols.append(j);vals.append(v)
        lower.append(lo);upper.append(hi)
    for f in range(n):
        for t in range(T):
            for k in range(4):
                c[ix(f,t,k,1)]=demand[f,t]*weight[f]+(15 if k>=2 else 0)
                if critical[f]:ub[ix(f,t,k,1)]=0
                pairs=[(ix(f,t,k,a),1) for a in [0,1]]
                if t==0:add(pairs,1 if k==0 else 0,1 if k==0 else 0)
                else:
                    for pk in range(4):
                        for a in [0,1]:
                            nk=0 if a==0 else min(3,pk+1)
                            if nk==k:pairs.append((ix(f,t-1,pk,a),-1))
                    add(pairs,0,0)
        add([(ix(f,t,k,1),1) for t in range(T) for k in range(4)]+[(slack0+f,-1)],-np.inf,6)
        c[slack0+f]=15
    for t in range(T):
        total=float(np.sum(D[:,t])*1.36)
        pairs=[(ix(f,t,k,0),D[f,t]*(1+.12*k)) for f in range(n) for k in range(4)]
        add(pairs+[(z0+t,-total)],-np.inf,float(supply[t]))
        # Exact unserved cost: shed cost + breaker loss - overlap with deliberate shedding.
        c[z0+t]=np.sum(demand[:,t]*weight)
        for f in range(n):
            j=joint0+f*T+t;c[j]=-demand[f,t]*weight[f]
            off=[(ix(f,t,k,1),-1) for k in range(4)]
            add([(j,1)]+off,-np.inf,0)
            add([(j,1),(z0+t,-1)],-np.inf,0)
            add([(j,1),(z0+t,-1)]+off,-1,np.inf)
    A=coo_matrix((vals,(rows,cols)),shape=(len(lower),N)).tocsc()
    res=milp(c,integrality=np.r_[np.ones(slack0),np.zeros(N-slack0)],bounds=Bounds(lb,ub),constraints=LinearConstraint(A,lower,upper),options={'time_limit':seconds,'mip_rel_gap':.025})
    SOLVER_LOG.append({'status':int(res.status),'message':str(res.message),'gap':float(getattr(res,'mip_gap',np.nan) or 0),'seconds':time.time()-started,'fallback':res.x is None})
    if res.x is None:return greedy(demand,supply,weight,critical,margin)
    return np.array([[round(sum(res.x[ix(f,t,k,1)] for k in range(4))) for t in range(T)] for f in range(n)],dtype=int)

def greedy(demand,supply,weight,critical,margin=.08):
    n,T=demand.shape;x=np.zeros((n,T),int);streak=np.zeros(n,int);count=np.zeros(n,int)
    for t in range(T):
        costs=weight+15*(count>=6)/np.maximum(demand[:,t],.1)+15*(streak>=2)/np.maximum(demand[:,t],.1)
        on=demand[:,t]*(1+margin)*(1+.12*np.minimum(streak,3))
        for f in np.argsort(costs):
            if on.sum()<=supply[t]:break
            if critical[f]:continue
            x[f,t]=1;on[f]=0
        count+=x[:,t];streak=np.where(x[:,t],streak+1,0)
    return x

def replay(demand,supply,weight,critical,shed):
    """Costs in MW-hours * priority; explicit shedding alone advances pickup streak.
    Limits apply to effective deliberate shedding. Overload does not extend streak.
    """
    n,T=demand.shape;x=np.asarray(shed,dtype=int).copy();critical=np.asarray(critical,bool)
    violation=int(x[critical].sum());x[critical]=0
    streak=np.zeros(n,int);counts=np.zeros(n,int);unserved=0.;long_cost=0.;overload_hours=0
    for t in range(T):
        draw=demand[:,t]*(1+.12*np.minimum(streak,3))*(1-x[:,t])
        overload=draw.sum()>supply[t]+1e-9
        if overload:overload_hours+=1
        off=np.ones(n) if overload else x[:,t]
        unserved+=float(np.sum(demand[:,t]*weight*off))
        long_cost+=15*int(np.sum((x[:,t]==1)&(streak>=2)))
        counts+=x[:,t];streak=np.where(x[:,t],streak+1,0)
    daily=15*int(np.maximum(counts-6,0).sum())
    return {'cost':unserved+long_cost+daily+30*violation,'unserved':unserved,'long_penalty':long_cost,'daily_penalty':daily,'critical_penalty':30*violation,'overload_hours':overload_hours}

def plan(rows,supply,margin=.08,method='milp'):
    out=[]
    for (date,station),g in rows.groupby(['date','grid_station']):
        fs=sorted(g.feeder_id.unique());g=g.sort_values(['feeder_id','hour'])
        d=g.pivot(index='feeder_id',columns='hour',values='demand_mw').reindex(fs).to_numpy()
        md=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs]
        s=supply[(pd.to_datetime(supply.date)==pd.Timestamp(date))&(supply.grid_station==station)].sort_values('hour').available_mw.to_numpy()
        if len(s)!=24 or d.shape[1]!=24:raise ValueError('Each station/day must have 24 hours')
        x=(solve_station if method=='milp' else greedy)(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),margin)
        if method=='milp':
            SOLVER_LOG[-1].update(station=str(station),date=str(date),forecast_replay=replay(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),x),no_shedding_forecast_replay=replay(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),np.zeros_like(x)))
        lookup={(f,h):int(x[i,h]) for i,f in enumerate(fs) for h in range(24)}
        out.extend({'row_id':r.row_id,'shed':lookup[r.feeder_id,r.hour]} for r in g.itertuples())
    return pd.DataFrame(out)

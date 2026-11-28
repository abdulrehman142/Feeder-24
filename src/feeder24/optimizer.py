"""24h finite-state MILP, pickup-aware; independent exact replay implementation."""
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
import time
SOLVER_LOG=[]

def solve_station_finite_state(demand, supply, weight, critical, margin=.08, seconds=2):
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
    """Fast one-hour subset fallback, including the cost of unavoidable overloads."""
    n,T=demand.shape;x=np.zeros((n,T),int);streak=np.zeros(n,int);count=np.zeros(n,int)
    eligible=np.flatnonzero(~np.asarray(critical,bool))
    if len(eligible)<=12:
        bits=((np.arange(1<<len(eligible))[:,None]>>np.arange(len(eligible)))&1)
        candidates=np.zeros((len(bits),n),int);candidates[:,eligible]=bits
    else:
        order=eligible[np.argsort(np.asarray(weight)[eligible])]
        candidates=np.zeros((len(order)+1,n),int)
        for k in range(1,len(order)+1):candidates[k,order[:k]]=1
    for t in range(T):
        draw=demand[:,t]*(1+margin)*(1+.12*np.minimum(streak,3))
        overload=((1-candidates)*draw).sum(axis=1)>supply[t]+1e-9
        unserved=np.sum(candidates*demand[:,t]*weight,axis=1)
        unserved[overload]=np.sum(demand[:,t]*weight)
        penalties=15*np.sum(candidates*((count>=6)+(streak>=2).astype(int)),axis=1)
        x[:,t]=candidates[np.argmin(unserved+penalties)]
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

def refine_plan(demand, supply, weights, critical, plan, margin):
    """Compare single-hour changes under nominal and reserve demand scenarios."""
    eligible = np.argwhere(np.broadcast_to(~np.asarray(critical, bool)[:, None], plan.shape))
    if not len(eligible):
        return plan
    batch = np.arange(1, len(eligible) + 1)
    f, h = eligible.T
    current = plan.copy()
    for _ in range(24):
        choices = np.repeat(current[None], len(batch) + 1, axis=0)
        choices[batch, f, h] ^= 1
        streak = np.zeros_like(choices[:, :, 0])
        cost = 15 * np.maximum(choices.sum(axis=2) - 6, 0).sum(axis=1)
        cost = cost.astype(float)
        for hour in range(plan.shape[1]):
            off = choices[:, :, hour]
            weighted = demand[:, hour] * weights
            lost = off @ weighted
            draw = ((1-off) * demand[:, hour] * (1 + .12*np.minimum(streak,3))).sum(axis=1)
            for factor in (1., 1.+margin):
                cost += .5 * np.where(draw*factor > supply[hour]+1e-9, weighted.sum(), lost)
            cost += 15 * ((streak >= 2) * off).sum(axis=1)
            streak = (streak + 1) * off
        best = int(cost.argmin())
        if cost[best] >= cost[0] - 1e-9:
            break
        current = choices[best].copy()
    return current


def plan(rows,supply,margin=.08,method='milp'):
    out=[]
    for (date,station),g in rows.groupby(['date','grid_station']):
        fs=sorted(g.feeder_id.unique());g=g.sort_values(['feeder_id','hour'])
        d=g.pivot(index='feeder_id',columns='hour',values='demand_mw').reindex(fs).to_numpy()
        md=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs]
        s=supply[(pd.to_datetime(supply.date)==pd.Timestamp(date))&(supply.grid_station==station)].sort_values('hour').available_mw.to_numpy()
        if len(s)!=24 or d.shape[1]!=24:raise ValueError('Each station/day must have 24 hours')
        solver={'milp':solve_station,'milp_legacy':solve_station_finite_state,'greedy':greedy}[method]
        x=solver(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),margin)
        if method in ['milp','milp_legacy']:
            SOLVER_LOG[-1].update(station=str(station),date=str(date),forecast_replay=replay(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),x),no_shedding_forecast_replay=replay(d,s,md.priority_weight.to_numpy(),md.critical.to_numpy(),np.zeros_like(x)))
        lookup={(f,h):int(x[i,h]) for i,f in enumerate(fs) for h in range(24)}
        out.extend({'row_id':r.row_id,'shed':lookup[r.feeder_id,r.hour]} for r in g.itertuples())
    return pd.DataFrame(out)

def solve_station_compact(demand, supply, weight, critical, margin=.03, seconds=2):
    """Equivalent replay MILP: only shed decisions and breaker states are binary.

    Continuous AND variables encode pickup and extended outages exactly because
    their inputs are binary. This avoids the eight binary transitions per hour
    in the original finite-state formulation.
    """
    started=time.time()
    demand=np.asarray(demand,float); supply=np.asarray(supply,float)
    weight=np.asarray(weight,float); critical=np.asarray(critical,bool)
    n,T=demand.shape; nt=n*T; z0=nt; r0=z0+T; long0=r0+3*nt; daily0=long0+nt; joint0=daily0+n; N=joint0+nt
    c=np.zeros(N); lb=np.zeros(N); ub=np.ones(N); ub[daily0:joint0]=T
    rows=[];cols=[];vals=[];lower=[];upper=[]
    def x(f,t):return f*T+t
    def add(pairs,lo=-np.inf,hi=np.inf):
        row=len(lower)
        for j,v in pairs:rows.append(row);cols.append(j);vals.append(v)
        lower.append(lo);upper.append(hi)
    D=demand*(1+margin)
    for f in range(n):
        for t in range(T):
            j=x(f,t); c[j]=demand[f,t]*weight[f]
            if critical[f]:ub[j]=0
            for k in range(1,4):
                r=r0+(k-1)*nt+j
                if t<k:ub[r]=0;continue
                # r = (1-x_t) AND x_(t-1) ... AND x_(t-k).
                add([(r,1),(j,1)],hi=1)
                for lag in range(1,k+1):add([(r,1),(x(f,t-lag),-1)],hi=0)
                add([(r,1),(j,1)]+[(x(f,t-lag),-1) for lag in range(1,k+1)],lo=1-k)
            q=long0+j;c[q]=15
            if t<2:ub[q]=0
            else:
                for lag in range(3):add([(q,1),(x(f,t-lag),-1)],hi=0)
                add([(q,1)]+[(x(f,t-lag),-1) for lag in range(3)],lo=-2)
            joint=joint0+j;c[joint]=-c[j]
            add([(joint,1),(j,-1)],hi=0)
            add([(joint,1),(z0+t,-1)],hi=0)
            add([(joint,1),(j,-1),(z0+t,-1)],lo=-1)
        c[daily0+f]=15
        add([(x(f,t),1) for t in range(T)]+[(daily0+f,-1)],hi=6)
    for t in range(T):
        total=float(D[:,t].sum());c[z0+t]=float(np.sum(demand[:,t]*weight))
        pairs=[(x(f,t),-D[f,t]) for f in range(n)]
        pairs.extend((r0+k*nt+x(f,t),.12*D[f,t]) for f in range(n) for k in range(3))
        add(pairs+[(z0+t,-1.36*total)],hi=float(supply[t])-total)
    A=coo_matrix((vals,(rows,cols)),shape=(len(lower),N)).tocsc()
    result=milp(c,integrality=np.r_[np.ones(r0),np.zeros(N-r0)],bounds=Bounds(lb,ub),constraints=LinearConstraint(A,lower,upper),options={'time_limit':seconds,'mip_rel_gap':.025})
    SOLVER_LOG.append({'formulation':'compact','status':int(result.status),'message':str(result.message),'gap':float(getattr(result,'mip_gap',np.nan) or 0),'seconds':time.time()-started,'fallback':result.x is None})
    if result.x is None:return greedy(demand,supply,weight,critical,margin)
    return np.rint(result.x[:nt]).reshape(n,T).astype(int)

# Selected on development scenarios; the original solver remains reproducible.
def solve_station(demand, supply, weight, critical, margin=.03, seconds=2):
    incumbent = solve_station_compact(demand, supply, weight, critical, margin, seconds)
    return refine_plan(demand, supply, weight, critical, incumbent, margin)

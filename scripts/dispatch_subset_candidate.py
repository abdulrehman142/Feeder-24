"""Offline challenger retained for reproducibility of the Team 25 audit."""
import numpy as np


def subset_refinement(demand, supply, weight, critical, initial, margin):
    """Search complete hourly switch combinations, including feeder-to-feeder swaps."""
    eligible = np.flatnonzero(~np.asarray(critical, bool))
    if not 0 < len(eligible) <= 8:
        return initial
    subsets = np.zeros((2**len(eligible), len(weight)), dtype=int)
    subsets[:, eligible] = (np.arange(len(subsets))[:, None] >> np.arange(len(eligible))) & 1
    # Approximate station forecast uncertainty with equally weighted load scenarios.
    factors = 1 + margin*np.array([-2., -1., -.5, 0., .25, .75, 1.5, 2.5, 4.])
    cumulative = np.r_[0., np.cumsum(factors)] / len(factors)
    weighted = demand * weight[:, None]
    current = initial.copy()
    for sweep in range(4):
        changed = False
        hours = range(demand.shape[1])
        for hour in (hours if sweep % 2 == 0 else reversed(hours)):
            choices = np.repeat(current[None], len(subsets), axis=0)
            choices[:, :, hour] = subsets
            excess = np.maximum(choices.sum(axis=2)-6,0).sum(axis=1)
            triples = (choices[:,:,2:] * choices[:,:,1:-1] * choices[:,:,:-2]).sum(axis=(1,2))
            cost = 15. * (excess + triples)
            nominal = cost.copy()
            # A switch affects pickup only in the next three hours.
            for t in range(hour, min(hour+4,demand.shape[1])):
                off = choices[:,:,t]
                consecutive = np.ones_like(off)
                pickup = np.zeros_like(off)
                for lag in range(1,min(t,3)+1):
                    consecutive *= choices[:,:,t-lag]
                    pickup += consecutive
                draw = ((1-off)*(1+.12*pickup)*demand[:,t]).sum(axis=1)
                limit = np.divide(supply[t]+1e-9,draw,out=np.full_like(draw,np.inf),where=draw>0)
                nominal += np.where(limit < 1.,weighted[:,t].sum(),off @ weighted[:,t])
                served_weight = cumulative[np.searchsorted(factors,limit,side='right')]
                cost += served_weight*(off @ weighted[:,t]) + (cumulative[-1]-served_weight)*weighted[:,t].sum()
            incumbent = np.flatnonzero((subsets == current[:,hour]).all(axis=1))[0]
            cost[nominal > nominal[incumbent] + 1e-9] = np.inf
            best = cost.argmin()
            if cost[best] < cost[incumbent] - 1e-8:
                current[:,hour] = subsets[best]
                changed = True
        if not changed:
            break
    return current

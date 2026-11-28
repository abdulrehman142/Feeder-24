"""Check the compact dispatch formulation against independently enumerated plans."""
import itertools
import unittest
import numpy as np
from feeder24.optimizer import replay, solve_station_compact, greedy
from scripts.dispatch_subset_candidate import subset_refinement

class CompactDispatchTests(unittest.TestCase):
    def test_matches_exhaustive_replay_across_supply_and_pickup(self):
        rng=np.random.default_rng(741)
        for trial in range(8):
            demand=rng.uniform(.5,4,(2,4));supply=demand.sum(axis=0)*rng.uniform(.45,1.2,4)
            weights=np.array([1.,4.]);critical=np.array([0,trial%2])
            eligible=np.flatnonzero(~critical.astype(bool));best=float('inf')
            for bits in itertools.product([0,1],repeat=len(eligible)*4):
                plan=np.zeros((2,4),int);plan[eligible]=np.array(bits).reshape(len(eligible),4)
                best=min(best,replay(demand,supply,weights,critical,plan)['cost'])
            plan=solve_station_compact(demand,supply,weights,critical,margin=0,seconds=3)
            self.assertAlmostEqual(replay(demand,supply,weights,critical,plan)['cost'],best,places=6)
            self.assertEqual(int(plan[critical.astype(bool)].sum()),0)

    def test_hourly_swaps_improve_or_preserve_scenario_replay(self):
        rng=np.random.default_rng(122)
        critical=np.array([1,0,0,0])
        weights=np.array([5.,1.,3.,8.])
        for _ in range(8):
            demand=rng.uniform(.4,4.,(4,10))
            supply=demand.sum(axis=0)*rng.uniform(.6,1.1,10)
            initial=rng.integers(0,2,size=(4,10))
            initial[0]=0
            candidate=subset_refinement(demand,supply,weights,critical,initial,.03)
            def score(plan):
                scales=1+.03*np.array([-2.,-1.,-.5,0.,.25,.75,1.5,2.5,4.])
                return np.mean([replay(demand*k,supply,weights,critical,plan)['cost'] for k in scales])
            self.assertLessEqual(score(candidate),score(initial)+1e-8)
            self.assertLessEqual(replay(demand,supply,weights,critical,candidate)["cost"],
                                 replay(demand,supply,weights,critical,initial)["cost"]+1e-8)
            self.assertEqual(int(candidate[0].sum()),0)

    def test_zero_supply_avoids_useless_shedding_penalties(self):
        d=np.ones((2,8));c=np.array([1,0])
        plan=solve_station_compact(d,np.zeros(8),np.array([5.,1.]),c,margin=0,seconds=3)
        self.assertEqual(int(plan.sum()),0)
        self.assertEqual(replay(d,np.zeros(8),np.array([5.,1.]),c,plan)['cost'],48)

    def test_daily_and_consecutive_penalties_match_enumeration(self):
        d=np.array([[1.,4.,2.,7.,3.,8.,2.,4.]])
        supply=np.array([.5,8.,1.,4.,6.,3.,1.,8.]);w=np.array([20.]);c=np.array([0])
        best=min(replay(d,supply,w,c,np.array([bits]))['cost'] for bits in itertools.product([0,1],repeat=8))
        plan=solve_station_compact(d,supply,w,c,margin=0,seconds=3)
        self.assertAlmostEqual(replay(d,supply,w,c,plan)['cost'],best)

    def test_fallback_does_not_shed_when_critical_load_already_overloads(self):
        d=np.ones((2,8));c=np.array([1,0]);w=np.array([5.,1.])
        plan=greedy(d,np.zeros(8),w,c,margin=0)
        self.assertEqual(int(plan.sum()),0)
        self.assertEqual(replay(d,np.zeros(8),w,c,plan)['cost'],48)

if __name__=='__main__':unittest.main()

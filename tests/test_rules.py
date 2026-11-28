import unittest
import numpy as np
from feeder24.optimizer import replay, solve_station
class ReplayTests(unittest.TestCase):
    def test_pickup_triggers_overload(self):
        d=np.ones((2,3))*5;x=np.array([[1,0,0],[0,0,0]])
        r=replay(d,np.array([10,10.5,10]),np.ones(2),np.zeros(2),x)
        self.assertEqual(r['overload_hours'],1);self.assertEqual(r['cost'],15)
    def test_cap_pickup_and_penalties(self):
        d=np.ones((1,8));x=np.array([[1,1,1,1,1,1,1,0]])
        r=replay(d,np.full(8,1.36),np.ones(1),np.zeros(1),x)
        self.assertEqual(r['long_penalty'],75);self.assertEqual(r['daily_penalty'],15)
        self.assertEqual(r['overload_hours'],0);self.assertEqual(r['cost'],97)
    def test_critical_instruction_ignored(self):
        r=replay(np.ones((1,1)),np.ones(1)*2,np.ones(1),np.ones(1),np.ones((1,1)))
        self.assertEqual(r['cost'],30);self.assertEqual(r['unserved'],0)
    def test_overload_does_not_create_pickup(self):
        r=replay(np.ones((1,2)),np.array([.5,1]),np.ones(1),np.zeros(1),np.zeros((1,2)))
        self.assertEqual(r['overload_hours'],1);self.assertEqual(r['cost'],1)
    def test_optimizer_matches_exhaustive_small_case(self):
        import itertools
        d=np.array([[2.,3.,1.,2.],[1.,2.,2.,1.]])
        supply=np.array([2.5,3.5,2.7,2.5]);weights=np.array([10.,3.]);critical=np.array([1,0])
        x=solve_station(d,supply,weights,critical,margin=0,seconds=3)
        best=min(replay(d,supply,weights,critical,np.array([[0]*4,list(bits)]))['cost'] for bits in itertools.product([0,1],repeat=4))
        self.assertAlmostEqual(replay(d,supply,weights,critical,x)['cost'],best)
    def test_optimizer_protects_critical(self):
        d=np.ones((2,4));x=solve_station(d,np.full(4,1.5),np.array([1000,100]),np.array([1,0]),margin=0,seconds=3)
        self.assertTrue((x[0]==0).all());self.assertTrue((x[1]==1).all())
if __name__=='__main__':unittest.main()

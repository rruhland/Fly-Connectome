import numpy as np

from scripts.experimental import tt537_dense_streaks as S
from scripts.experimental import tt537_streak_report as R


def test_shutter_responds_to_prior_even_only_and_bridges_short_blind_period(monkeypatch):
    inbound=np.array([0.,.75,1.,0.,-3.,0.])
    outbound=np.array([0.,-.24,1.,0.,3.,0.])
    far=np.array([0.,1.2,1.,0.,-3.,0.])
    seen={0:far,2:inbound,4:None,6:None,8:None,10:inbound,12:outbound}
    shots=[]
    def fake(self,t,*args):
        if t%2 and self.dense:shots.append(t)
        return seen.get(t,inbound),None,False,None,None
    monkeypatch.setattr(S.V.Interleaved,'step',fake)
    a=S.Shutter.__new__(S.Shutter);a.until=-1
    from collections import Counter
    a.count=Counter()
    for t in range(14):a.step(t,None,None)
    assert shots==[3,5,7,11]
    assert a.count['odd_shuttered']==3


def test_deadline_count_distinguishes_issued_command_from_full_control_and_sim_time():
    d=[dict(points=[dict(timing=[[.015,.019,.008,.009],[.021,.025,.0175,.018]],
                         point_cpu_s=.039,point_wall_s=.045,physical_s=.03)])]
    r=R.timings(d)
    assert r['above_16p67_count']==[1,2,1,1]
    assert r['above_16p67_fraction']==[.5,1.,.5,.5]
    assert r['physically_simulated_s']==.03

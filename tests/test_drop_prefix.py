import numpy as np
from scripts.continual import drop_prefix as prefix
from scripts.continual import table_anchor as study
from scripts.continual import table_anchor_score as score


def test_reporting_and_actuation_agree_inside_limits():
    limits = np.array([[.08]*6,[-2.]*6,[2.]*6])
    r = np.array([.1,-.2,.3,.25,-.72,0.])
    command = np.array([.15,.1,-.1,.12,.35,0.])
    for scale in prefix.link.GAINS:
        observed = prefix.reported(r,scale)
        np.testing.assert_allclose(prefix.reported(observed,1./scale),r)
        u = command.copy()
        u[4] /= scale
        np.testing.assert_allclose(prefix.physical(u,observed,limits,scale),command)


def test_held_out_layout():
    for panel in range(2):
        jobs = [study.design(panel,k) for k in range(12)]
        assert sorted((s,i) for s,i,g in jobs[:8])==sorted(study.prior.KEYS)
        for i in range(2):
            assert sorted(g for _,f,g in jobs if f==i)==[0,0,1,1,2,2]
        assert all(g==0 for _,_,g in jobs[8:])


def test_calibration_reads_only_the_prefix():
    class Body:
        def step(self,prev,now,before,current,goal):
            return now+.75*(goal-now)
    q = np.zeros((9,6))
    q[:,4] = np.linspace(-.7,-.65,len(q))
    h = [[x.tolist(),x.tolist(),None] for x in q]
    u = np.full((8,6),.15)
    limits = [[.08]*6,[-2.]*6,[2.]*6]
    one = study.identify(Body(),h,u,limits)
    u[4:] = np.nan
    assert study.identify(Body(),h[:5]+[None],u,limits)==one


def test_choice_ablations_and_surprise():
    z = dict(diverse=np.arange(3)[None])
    home = prefix.link.HOME
    s = score.select(z,0,1,False,home+.04,home+.05,0)
    assert s['known']==2 and s['switched']==2 and s['during']==0
    assert s['wins']==0 and s['faults']==s['diverse']==1

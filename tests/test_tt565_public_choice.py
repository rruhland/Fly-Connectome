import numpy as np

from scripts.experimental import tt565_public_choice as P
from scripts.experimental import tt565_committed_course as C


def test_current_choice_commits_once_without_blending(monkeypatch):
    class Base:
        def command(self,*_):return np.zeros(6)

    class Blade:
        def center_at(self,_):return np.zeros(3)

    class Alt:
        def __init__(self,*_):
            self.base=Base();self.blade=Blade();self.t=0;self.compute=0.

        def command(self,*a):
            v=self.base.command(*a);self.t+=1
            if self.t>=3:v=v+.04
            return v

    monkeypatch.setattr(P.prior,'Actor',Alt)
    monkeypatch.setattr(P.course,'params',lambda *a:np.zeros((3,4)))
    t=dict(prior=dict(axes=np.eye(5)[:,:3]))
    a=P.Committed(t,forced=P.BASE);b=P.Committed(t,forced=P.WIDE)
    z=np.zeros(6);s=np.ones(6);args=(np.array([.14,-.7,.92,1.,-3.,.1]),z,z,s,-s,s)
    for i in range(5):
        out=[v.command(*args) for v in (a,b)]
        if i<2:
            np.testing.assert_array_equal(out[0],out[1]);assert a.selected is b.selected is None
        else:
            np.testing.assert_array_equal(out[0],z)
            np.testing.assert_allclose(out[1],.04)
    assert a.first['clock']==b.first['clock']==2
    assert a.first['features']==b.first['features']
    assert a.first['prefix']==b.first['prefix']


def test_sealed_training_and_exam_are_independent_of_older_rehearsal():
    p=C.check();d=p['deck'];x=C.original.check()
    all_=[int(i) for q in d.values() for i in q['fingerprints']]
    assert len(all_)==len(set(all_))==80
    used={int(i)for q in x['new'].values() for i in q['fingerprints']}
    assert not used&set(all_)
    assert len(p['old'])==12 and all(v['n']>=2 for v in p['old'])
    assert not set(p['fields'])&{'id','width','score','clock','contact'}


def test_signed_targets_preserve_ties_without_a_false_positive_bias():
    a=np.eye(10);a[:,0]=1.
    np.testing.assert_array_equal(P.fit(a,np.zeros(10)),np.zeros(10))

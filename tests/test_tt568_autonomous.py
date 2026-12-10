from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt568_full_streaks as C


def test_autonomous_gate_only_uses_current_public_cue(monkeypatch):
    class Incumbent:
        def __init__(self,*_):
            self.prior=SimpleNamespace(age=-1)
            self.seen=0

        def command(self,x,*_):
            if x is not None and x[4]<-.85:
                self.prior.age=self.seen;self.seen+=1
            elif x is not None and x[4]>.85:
                self.seen=0;self.prior.age=-1
            return np.zeros(6)

    monkeypatch.setattr(C.lesson.P,'Player',Incumbent)
    monkeypatch.setattr(C.lesson.R.rails.stock,'Player',Incumbent)
    w=np.zeros((5,27));w[0,0]=.05
    a=C.Autonomous(w);v=C.Autonomous(None)
    q=np.zeros(6);s=np.ones(6);args=(q,q,s,-s,s)
    def obs(vy):return np.array([0.,-.65,.94,0.,vy,0.])
    for i,x in enumerate((None,obs(.9),obs(-3.),obs(-3.),obs(.95),obs(-2.))):
        got=a.command(x,*args)
        np.testing.assert_array_equal(v.command(x,*args),q)
        assert np.isclose(got[0],.05 if i in (2,3,5) else 0.)
    assert a.cues==2 and a.first==2 and a.n==3


def test_sealed_old_and_new_are_full_distinct_rosters():
    p=C.check();q=C.lesson.check()
    held={c['id']for grp in ('fit','held') for c in q[grp]}
    new={c['id']for c in p['deck']['assessment']};old={c['id']for c in p['old']}
    assert len(new)==24 and len(old)==12 and not new&old
    assert not (new|old)&held
    assert max(c['n']for c in p['old'])==53

import numpy as np
from scripts.continual import joint_rhythm as learn


def test_shared_and_independent_mutations_are_bounded_and_paired():
    seeds = np.zeros((7,30,3),int)
    a,b = [learn.mutations(seeds,np.random.default_rng(5),8.,k) for k in (True,False)]
    assert a.shape==b.shape==(learn.N,30,3)
    assert abs(a).max()<=8 and abs(b).max()<=8
    assert not np.diff(a,axis=-1).any() and np.diff(b,axis=-1).any()
    assert np.corrcoef(a.ravel(),b.ravel())[0,1]>.6


def test_rehearsal_preserves_active_criterion():
    hit = [.08,.048,.02,.2]
    weak = [.2,.044,.02,.3]
    assert learn.merit([hit,hit,hit])>learn.merit([hit,hit,weak])>learn.merit([hit,hit])
    assert learn.base.events([hit,hit,weak])==[True,False,False,False]

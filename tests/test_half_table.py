import numpy as np
from scripts.continual import half_table_score as s


def test_public_side_and_suppressed_misses():
    sides = s.job.outcome(np.array([True,True,False]),np.array([[-.1,.3],[0.,.2],[.5,.4]]))
    np.testing.assert_array_equal(sides,[-1,1,0])


def test_reuse_and_isolation():
    shared,indep = s.Memory('shared'),s.Memory('independent')
    for m in (shared,indep):
        m.observe(1,2,True,False,True)
        m.observe(1,3,False,False,True)
    assert shared.choose(-1)==2 and indep.choose(-1)==0
    assert shared.bank(-1)[3,0]==2 and indep.bank(-1)[3,0]==1


def test_recount():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert out['trials']==3045 and out['gates']==dict(reuse=False,room=True,live=False,update=False)

import numpy as np

from scripts.experimental import tt217_phase_admission as test


def test_bounce_projection_preserves_the_lateral_and_settled_gate():
    x=np.array([-.2141634213,-.5330058262,.9031664087,.0490993019,-4.4563963915,-1.8582618699])
    p,used=test.height(x,False)
    assert used and np.array_equal(p[:1],test.parent.projection(x)[:1]) and .95<p[1]<.98
    assert test.height(x,True)[1] is False
    assert np.array_equal(test.height(x,True)[0],test.parent.projection(x))
    x[-1]=1.2
    assert test.height(x,False)[1] is False


def test_early_fix_only_reaches_centered_prototype_without_widening_support():
    packet=test._read(test.parent.PLAN)['donors']
    x=np.array([-.2141634213,-.5330058262,.9031664087,.0490993019,-4.4563963915,-1.8582618699])
    p=test.parent.retrieve
    q=np.zeros(6)
    for tag in ('mounted-lesson','centered-lesson'):
        cue=packet[tag]['roots']
        assert p(cue,x,q,q)[0] is None
        got,why=test.retrieve(cue,x,q,q,False,p)
        assert (got is not None)==(tag=='centered-lesson')
        assert (why is None)==(tag=='centered-lesson')

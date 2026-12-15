import numpy as np
from scripts.continual import central_recovery as job, central_recovery_score as s


def test_recovery_is_common_and_bounded():
    previous = dict(original=np.array([True,False,False]),target=np.full((3,21),np.nan))
    previous['target'][1:,7:12] = np.array([[-1.]*5,[.5]*5])
    np.testing.assert_array_equal(job.central(previous),[-.25]*5)
    ref = np.array([0,1,-.26,-1,-.25,.25])
    step = np.full(6,.1)
    u = job.command(ref,step,job.central(previous))
    np.testing.assert_allclose(u,[-.8,-.8,.1,.8,0.,0.])


def test_recovery_recount():
    d = s._read(s.ROOT/'results.json')
    assert d==s.report()
    assert len(d['missed'])==10 and set(d['missed'])<=set(d['pan_away'])
    assert d['stats']['all']['all_nine']['coverage'][0]==23
    assert d['stats']['misses']['contact']['coverage'][0]==0


def test_prefix_requires_identical_sequence_and_subnanometre_precision():
    from scripts.continual.central_precision import compare
    import pytest
    e = dict(step=234,kind='bounce',ball=[.1,.2,.3])
    assert compare([e],[e])==dict(ball=0.)
    assert 0.<compare([dict(e,ball=(.1,.2,.30000000001))],[e])['ball']<1.e-9
    for changed in [dict(step=235),dict(kind='contact'),dict(ball=[.1,.2,.30000001])]:
        with pytest.raises(AssertionError):
            compare([e|changed],[e])
    with pytest.raises(ValueError):
        compare([],[e])


def test_new_reliable_arrivals_survive_all_variants():
    d = s._read(s.ROOT/'results.json')
    stats = d['stats']
    assert stats['shallow']['all_nine']['coverage']==[14,23,24,20,25]
    assert stats['all']['all_nine']['new']==[5,16,18,26,28]
    assert stats['misses']['contact']['coverage'][1]==10
    assert stats['misses']['legal']['coverage'][1]==2
    assert d['advance'] and not d['replace']
    affected, = s._read(s.ROOT/'trial-1-3.json')['event_differences']
    assert affected['launch']==11038 and max(affected['peak'].values())<1.e-9

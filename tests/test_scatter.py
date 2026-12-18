import numpy as np
import pytest
from scripts.continual import scatter, diagonal, stance_pairs as pairs, release_clearance
from scripts.continual import body_lessons_score as lessons


def test_starts_have_correct_timing_and_geometry():
    for test in (scatter,diagonal):
        starts = [test.condition(i) for i in range(8)]
        assert [r for r,_ in starts[:4]]==[r for r,_ in starts[4:]]
        assert len(set(r for r,_ in starts))==4
        assert all(c[1]==2 for _,c in starts)
        assert all(a[1]!=b[1] for a,b in zip(starts[:4],starts[4:]))
        with pytest.raises(ValueError):
            test.condition(8)
    assert not set(scatter.condition(i)[0] for i in range(4)).intersection(
        diagonal.condition(i)[0] for i in range(4))


def test_release_clearance_grid_matches_benchmark():
    locations = list(release_clearance.grid())
    assert len(set(locations))==len(locations)==226
    samples = [release_clearance.release(*r) for r in locations]
    for i in range(4):
        assert scatter.condition(i)[0] in samples
    assert release_clearance.release(0,0,64)[1]==(0.,0.,0.)


def test_pair_dependence_tracks_deliberate_convergence():
    rng = np.random.default_rng(507)
    offsets = rng.normal(size=(36,2,1,5))
    curve = np.linspace(1.,0.,47)
    values = rng.normal(size=(36,1,47,5))+offsets*curve[None,None,:,None]
    gain = pairs.dependence(values)
    np.testing.assert_allclose(gain, np.broadcast_to(curve[:,None],gain.shape),atol=1.e-8)
    assert np.max(abs(pairs.dependence(values,True)-gain))>.1


def test_rate_readout_uses_actual_reference_and_joint_limits():
    limits = np.stack([np.full(5,.1),-np.ones(5),np.ones(5)])
    desired = np.full(5,.96)
    rate = pairs.step(desired,np.array([.99,.94,0.,1.,.88]),limits[0])
    np.testing.assert_allclose(rate,[-.3,.2,.8,-.4,.8])
    refs = pairs.integrate(np.full(5,.99),np.full((2,5),.8),limits)
    assert (refs[1:]==1.).all()


def test_transfer_cannot_be_carried_by_one_first_drop_or_lost_milestones():
    def compare(a,b):
        rows = [dict(a=dict(flights=x),b=dict(flights=y)) for x,y in zip(a,b,strict=True)]
        return lessons.compare(rows,'a','b')
    assert not compare([3,3,3,18,3,3],[3]*6)['passed']
    assert not compare([2,5,3,3,6,3],[3]*6)['passed']
    assert compare([3,5,3,3,6,3],[3]*6)['passed']

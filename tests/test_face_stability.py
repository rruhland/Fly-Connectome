"""CL1681. Decoder, filtered movement, rank constraints and held evidence."""
import json

import numpy as np

from scripts.continual import face_stability as m
from scripts.continual import face_stability_capacity as capacity
from scripts.continual import face_stability_score as score
from scripts.continual import intercept_memory

LIMITS = np.array([[.08]*5,[-1.]*5,[1.]*5])


def test_clipped_decode_agrees_with_unmodified_motor():
    rng = np.random.default_rng(1681)
    c = rng.normal(size=(14,11))*np.r_[np.ones(5),np.full(5,.1),4.]
    clock = np.linspace(5.,45.,14)
    r = rng.uniform(-1.,1.,size=(14,5))
    t,u,excursion = m.decode(c,clock,r,LIMITS)
    assert np.any(excursion>0) and abs(u).max()<=.8
    assert np.array_equal(t,np.maximum(7.,clock+c[:,10]))
    for j in range(len(c)):
        assert np.array_equal(u[j],intercept_memory.decode(c[j],clock[j],r[j],LIMITS))


def test_reference_limit_before_filter_and_fractional_clock():
    rate = np.zeros((1,46,5))
    rate[0,:3] = .5
    rate[0,5] = -.5
    ref = np.full((1,5),.95)
    kernel = np.tile([.25,.75],(5,1))
    pose = m.samples(rate,ref,np.array([5.5]),LIMITS,kernel)
    reference = [.95]
    for u in rate[0]:
        reference.append(np.clip(reference[-1]+.08*u[0],-1.,1.))
    actual = .95 + np.r_[0.,np.cumsum(np.convolve(np.diff(reference),kernel[0]))]
    expected = np.interp(np.arange(3.5,8.5),np.arange(len(actual)),actual)
    np.testing.assert_allclose(pose[0],np.repeat(expected[:,None],5,axis=1))


def test_speed_of_translating_plane_at_fixed_anchor():
    class Arm:
        @staticmethod
        def pose(q):
            return np.column_stack((q[:,:3],np.tile([-1.,0.,0.],(len(q),1))))
    c = np.zeros((1,11))
    c[0,[0,5]] = [.195,.01]
    f = np.array([[.04,.9,.4,0.,-4.,0.]])
    motion = m.movement(c,f,np.zeros((1,5)),LIMITS,np.ones((5,1)),Arm(),np.zeros(3))
    np.testing.assert_allclose(motion['drive'][0,1],.6)
    assert m.turn_degrees(motion)[0]==0.


def test_tangent_solution_handles_redundant_equalities():
    rng = np.random.default_rng(18)
    a = rng.normal(size=(4,8,10))
    p = rng.normal(size=(4,6,10))
    p[:,5] = p[:,3]
    b = rng.normal(size=(4,8))
    steps = m.constrained(a,p,b)
    np.testing.assert_allclose(p@steps[:,:,None],0.,atol=1.e-11)
    errors = (a@steps[:,:,None])[:,:,0]+b
    assert np.all(np.linalg.norm(errors,axis=1)<np.linalg.norm(b,axis=1))


def test_relaxed_linear_bound():
    floor,status = capacity.linear_floor(3.,np.array([1.,2.]),np.eye(2),np.array([[0.,1.]]))
    assert status==0 and np.isclose(floor,2.95)


def test_recorded_training_and_held_roster():
    assert score.digest(m.ROOT/'PROTOCOL.md')==m.LOCK
    assert score.digest(m.ROOT/'CAPACITY.md')==capacity.LOCK
    data,diagnostic = [json.loads((m.ROOT/file).read_text()) for file in ('results.json','capacity.json')]
    for b in (data,diagnostic):
        assert all(score.digest(k)==v for k,v in b['pins'].items())
    assert data['teaching_rows']==len(diagnostic['rows'])==2216
    assert data['body_windows']==8208
    assert len({r['launch'] for r in data['rows']})==24
    assert len(data['rows'])==93
    for panel,summary in data['panels'].items():
        d = [r[panel]['steady'] for r in data['rows']]
        assert np.median([r['turn'] for r in d])==summary['steady']['turn']['median']
        assert sum(r['position']<=.001 and r['drive']<=.03 for r in d)==summary['steady']['protected']
    assert not data['panels']['filtered']['passed']
    assert diagnostic['summary']['old_median']==data['training']['original']['turn']['median']
    with np.load(m.ROOT/'edits.npz') as archive:
        assert archive['delta'].shape==(2216,11)
        assert not np.any(archive['delta'][:,10])


def test_recorded_check_uses_the_same_launch_groups():
    recorded = json.loads((m.ROOT/'calibration.json').read_text())
    panel = json.loads((m.ROOT/'results.json').read_text())
    def ids(data):
        return {(r['launch'],r['leg']) for r in data['rows']}
    assert ids(recorded)==ids(panel)
    assert all(r['usable'] for r in recorded['rows'])
    assert all(score.digest(k)==v for k,v in recorded['pins'].items())
    for key in ('filtered','rigid'):
        for name,median in recorded['medians'][key].items():
            assert np.median([r[key][name] for r in recorded['rows']])==median

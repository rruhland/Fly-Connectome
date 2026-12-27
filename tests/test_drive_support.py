import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import pytest

from scripts.continual import drive_support as core, drive_support_score as study


def test_convex_distance():
    tri = core.Hull([[0.,0.],[1.,0.],[0.,1.]])
    assert tri.distance(np.array([.5,.5]))==pytest.approx(0)
    assert tri.distance(np.array([1.,1.]))==pytest.approx(.5)
    assert tri.distance(np.array([-3.,0.]))==pytest.approx(3)
    point = core.Hull([[5.,-2.]])
    assert point.distance(np.array([3.,-2.]))==pytest.approx(2)


def test_joint_requires_shared_weights():
    def seq(i,pairs):
        z = np.zeros((len(pairs),33))
        z[:,[3,30]] = pairs
        return core.Intervals(i,z[:,:3],z[:,3:30],z[:,30:])
    support = core.Support([seq(0,[[0.,0.],[2.,2.]])])
    r = support.assess(seq(1,[[1.,2.],[1.,1.]]))['rows']
    assert r[0]['history']==pytest.approx(0)
    assert r[0]['joint']==pytest.approx(.5)
    assert r[1]['joint']==pytest.approx(0)


def test_periodic_constant_and_wrap():
    gains = np.ones((3,9))
    constant = np.tile([1.,-3.,2.],(8,1))
    z = core.periodic('fixed',constant,gains)
    np.testing.assert_allclose(z.matrix(),0.,atol=1.e-9)
    u = np.array([1.,2.,3.,4.,5.,6.])[:,None]+np.arange(3)
    s = core.periodic('ramp',u,gains)
    np.testing.assert_allclose(s.measured[0],[.76]*3,atol=1.e-9)
    np.testing.assert_allclose(s.measured[1],[-4.76]*3,atol=1.e-9)
    np.testing.assert_allclose(s.measured.sum(0),0.,atol=1.e-9)
    other = core.periodic('rotate',np.roll(u,1,axis=0),gains)
    np.testing.assert_allclose(other.matrix(),np.roll(s.matrix(),1,axis=0),atol=1.e-9)


def test_prior_receipt_and_step_changes():
    u = np.array([[4.,0.,0.],[12.,0.,0.],[21.,0.,0.]])
    assert core.envelope(u)['compatible']==2
    a = core.Intervals.active('a',u,u)
    u[-1] += 30
    b = core.Intervals.active('b',u,u)
    np.testing.assert_array_equal(a.command,b.command)
    np.testing.assert_array_equal(a.basis,b.basis)
    assert not np.array_equal(a.measured,b.measured)


def test_evidence_pins():
    evidence = json.loads((study.ROOT/'results.json').read_bytes())
    for k,v in evidence['pins'].items():
        raw = study.logs.recorded().encode() if ':' in k else Path(k).read_bytes()
        assert sha256(raw).hexdigest()==v
    for panel in ('frozen','growing','cycles','active'):
        data = evidence[panel]
        summary = data['summary']['all'] if panel=='cycles' else data['summary']
        assert core.summarize(data['records'])==summary
    assert len(evidence['cycles']['records'])==104
    assert len(evidence['active']['records'])==24


def test_ray_tolerance_and_archive():
    from scripts.continual.drive_support_rays import fraction
    data = np.array([[0.,0.],[1.,1.]])
    assert fraction(data,np.array([4.,4.]))==pytest.approx(.5)
    assert fraction(data,np.array([1.,1.]))==pytest.approx(1.)
    assert fraction(data,np.array([-2.,0.]))==pytest.approx(.5)
    evidence = json.loads((study.ROOT/'rays.json').read_bytes())
    assert len(evidence['rows'])==8
    for r in evidence['rows']:
        assert min(r['joint']['values'])==r['joint']['minimum']
        assert r['joint']['minimum']<=r['history']['minimum']+core.TOL

import numpy as np
from scripts.continual import tool_control as test,tool_control_score as audit


def test_decode_unoriented_impulse():
    for angles in ((0.,0.),(-.1,.1),(.12,-.05)):
        for scale in (-5.,2.):
            np.testing.assert_allclose(test.skill.decode(scale*test.skill.unit(angles)),angles)


def test_local_correction_respects_body_map():
    class Map:
        def pose(self,q):
            return np.array([[0.,0.,0.,1.,0.,0.]])
        def tangent(self,q):
            J = np.zeros((6,5))
            J[4,2] = 1.
            J[5,1] = .8
            return J
    limits = np.tile([.1,-.2,.2],(5,1)).T
    q = np.zeros(5)
    q[1] = .19
    x = test.correct(Map(),q,[.1,-.1],limits)
    assert x[1]==.2 and -.11<x[2]<-.09
    np.testing.assert_array_equal(test.correct(Map(),q,[0,0],limits),q)
    np.testing.assert_array_equal(x[[0,3,4]],q[[0,3,4]])


def test_paired_outcomes():
    d = test._read(test.ROOT/'results.json.gz')
    assert all(test.digest(k)==v for k,v in d['pins'].items())
    assert d['passed']==audit.passes(d['stats'],'frame')
    assert d['oracle']==audit.passes(d['stats'],'truth')
    for panel in d['stats'].values():
        for r in panel.values():
            assert r['legal']==panel['frozen']['legal']+len(r['saved'])-len(r['lost'])
            assert r['stable']<=r['legal']<=r['hit']<=r['n']
            assert r['legal']==r['by']['win']['legal']+r['by']['fault']['legal']

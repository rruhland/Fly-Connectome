import numpy as np
from scripts.continual.edge_feedback import ROOT,_read,digest,observe


class Arm:
    def pose(self,q):
        return np.array([[0.,0.,0.,0.,1.,0.]])
    def tangent(self,q):
        t = np.zeros((6,5))
        t[3,4] = 1.
        return t


def test_geometry_checks_are_independent_of_credit():
    def take(x,spin,legal=False):
        return observe(Arm(),np.zeros(5),np.array([x,.02,0.]),np.array([0.,1.,0.]),
                       np.array([0.,1.,spin]),True,legal)['allow']
    assert take(.01,0.)['either']
    assert not take(.08,0.,True)['radius'] and take(.08,0.)['handle']
    assert take(.01,.4)['radius'] and not take(.01,.4)['handle']


def test_alternate_archive_has_too_few_large_errors():
    r = _read(ROOT/'results.json')
    assert all(digest(k)==h for k,h in r['pins'].items())
    assert not any(r['passed'].values())
    assert r['sections']['replay']['total']['all']['large']==0
    for name in ('ab0','ba0'):
        g = r['diagnostic'][name]
        assert g['all']['context']['nominal_losses']==1
        assert g['either']['context']['nominal_losses']==0

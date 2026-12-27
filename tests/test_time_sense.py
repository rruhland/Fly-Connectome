"""CL1823. Retiming direction and feedback removal."""
from pathlib import Path

import numpy as np

from scripts.continual import time_sense_score as score
from scripts.continual import time_sense as policy


def test_current_clock_only_and_limited_slope():
    frames = [dict(choice=dict(originalH=5.,ratio=k),opening=dict(rise=.8,ratio=.55))
              for k in (.55,.65,.78)]
    queries = []
    def read(h,*args):
        queries.append(h)
        return np.array([10*h,-h,0])
    x = policy.design(frames,np.zeros(3),read)
    assert queries==[5.,4.]*3
    assert x.shape==(3,3,3)
    np.testing.assert_array_equal(x[:, :, 0],-4*np.eye(3))
    np.testing.assert_array_equal(x[:, :, 1],np.eye(3))
    np.testing.assert_array_equal(x[:, :, 2],0)


def test_cut_only_current_feedback_terms():
    w = np.ones((2,*policy.SIZE))
    lost = policy.erase(w)
    assert w.all()
    assert not lost[:,:,policy.FEEDBACK].any()
    assert lost[:,:,[0,2,3,4]].all()
    a = np.arange(140).reshape(4,35).astype(float)
    z = np.ones((4,3,3))
    v = policy.values(a,z,lost)
    for j in (0,1,3,7,8,9,10,11,12):
        np.testing.assert_array_equal(v[0,:,j],a[:,j])
    assert (v[0,:,2::11]==a[:,2::11]+3.).all()


def test_fit_and_score_pins_and_totals():
    w = score.weights()
    np.testing.assert_array_equal(w[1],w[-1])
    np.testing.assert_array_equal(w[3],policy.erase(w[1]))
    d = score.engine.read(score.ROOT/'results.json.gz')
    assert score.pins(list(map(Path,d['pins'])))==d['pins']
    for name,r in [('broad',d['rows'][:64]),('desk',d['rows'][64:])]:
        assert score.summarize(r)==d['stats'][name]
        for item in r:
            for j,k in enumerate(score.ROLES):
                assert item['phases'][6][j]==item[k]['n']
                assert item[k]['floor']==min(a[j] for a in item['phases'])

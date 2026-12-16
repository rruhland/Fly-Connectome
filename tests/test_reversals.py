import numpy as np
from scripts.continual import reversals as study


def replay(y,limit=1.):
    q = np.zeros((len(y),5))
    q[:,0] = y
    u = np.zeros_like(q)
    u[0,0] = .5
    u[1:,0] = -.5
    limits = np.tile([.075,-1.,limit],(5,1)).T
    s = study.Session()
    r, = study.stream(s,q,q+.005,u,limits)
    return r,s


def test_stop_and_censor():
    r,s = replay([0.,.01,.02,.03,.029])
    assert r['status']=='clean' and r['end']==4
    np.testing.assert_allclose(r['label'],.02)
    assert s.carry.shared.a.any() and not s.frozen.shared.a.any()
    c,s = replay([0.,.01,.02,.03,.029],.03)
    assert c['status']=='limit' and 'label' not in c
    assert not s.carry.shared.a.any()


def test_predictions_precede_outcome():
    a,_ = replay([0.,.01,.02,.03,.029])
    b,_ = replay([0.,.01,.009,.008,.007])
    assert a['pred']==b['pred'] and a['label']>b['label']==0.


def test_saved_streams():
    data = study.report()
    saved = study._read(study.ROOT/'results.json.gz')
    for d in (data,saved):
        del d['cpu']
    assert data==saved

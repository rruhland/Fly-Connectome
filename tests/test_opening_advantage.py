import json

import numpy as np

from scripts.continual import opening_advantage as adv


def test_history_mask_does_not_change_clock_or_learner():
    w = np.zeros((11, 5))
    w[0, 0] = .5
    w[3, 1], w[4, 2], w[10, 3] = 1., 2., 3.
    x = np.ones(11)
    mean = np.array([0., 0., 0., 0., 1.])
    assert adv.choose(w, mean, x) == [3, 2, 1, 4]
    assert np.all(x == 1.)


def test_fitting_cancels_any_constant_release_effect():
    a = [dict(x=np.eye(11)[i], reward=np.arange(5.)+i) for i in range(6)]
    b = [dict(x=d['x'], reward=d['reward']+10*j) for j,d in enumerate(a)]
    for x,y in zip(adv.fit(a), adv.fit(b), strict=True):
        np.testing.assert_allclose(x,y)


def test_order_and_prior():
    data = json.loads((adv.ROOT/'results.json').read_bytes())
    w, mean = adv.fit(data['train'])
    for split in ('train', 'evaluation'):
        prev = {}
        for r in data[split]:
            k = (r['panel'], r['group'])
            a,b = prev.get(k,(None,None))
            np.testing.assert_allclose(r['x'][7:], np.clip([0 if a is None else (a-.69)/.12,
                0 if b is None else (b-70)/45, a is not None,b is not None],-2,2))
            prev[k] = r['lesson']
            if split == 'evaluation':
                assert adv.choose(w, mean, r['x'])==r['choice'][:4]


def test_guard_and_reference():
    _,r,z = next(adv.control.cases([]))
    u = adv.movements(r,z,json.loads(adv.pitch.BASE.read_bytes()),
                      json.loads(adv.pitch.FOLLOW.read_bytes())['w'])
    np.testing.assert_array_equal(u[-2],r['commands'][0])
    assert np.abs(np.diff(u,axis=1)).max()<=8
    assert np.max(abs(u))<=34
    assert np.max(abs(u-r['params'][110:115]))<=34
    assert abs(np.diff(u[:-2,:r['stop'],1:4], n=2, axis=1)).max()<=7
    assert abs(np.diff(u[:-2,r['k']-2:r['stop'],1:4], n=2, axis=1)).max()<=4
    assert np.all(u[-1,r['start']:] == r['params'][110:115])

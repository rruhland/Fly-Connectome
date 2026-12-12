from pathlib import Path
import numpy as np

from scripts.experimental import tt992_target_space as M,tt993_flight_gains as H
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_target_shift_and_awards():
    x = [.1,-.72,.96,.3,-3.,.45]
    assert M.target(x,[0.,0.,0.]) is x
    y = M.target(x,[.05,-.05,1.])
    np.testing.assert_allclose(np.subtract(y,x),[.05,.05,-.05,0,0,0])
    p = _read(M.PLAN)
    s = _read(M.ROOT/'summary.json')
    assert s['protocol']==_hash(M.PLAN)
    assert len(p['acts'])==15
    rows = []
    for i,h in enumerate(s['files']):
        assert _hash(M.path(i))==h
        rows.extend(_read(M.path(i))['rows'])
    assert len(rows)==45 and all(r['c']['paid']==r['paid'][0] for r in rows)
    assert sum(any(r['paid'][1:]) and not r['c']['paid'] for r in rows)==8


def test_flight_differences_and_awards():
    p = _read(H.PLAN)
    s = _read(H.ROOT/'summary.json.gz')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert s['protocol']==_hash(H.PLAN) and not s['advance']
    for r in s['rows']:
        x = np.array(r['x'])
        for h in np.eye(3):
            np.testing.assert_allclose(H.coords(x+H.perturb(x,h)),H.coords(x)+H.RADIUS*h)
        np.testing.assert_allclose(H.learn(np.array(r['actions']),np.array(r['train'])),r['slopes'])
    np.testing.assert_array_equal(np.array([r['test'] for r in s['rows']]).sum((0,1,3)),[35,31,30])

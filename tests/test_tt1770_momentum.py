from pathlib import Path

import numpy as np

from scripts.experimental import tt1770_momentum as M
from hashlib import sha256
import json

TRANSFER = Path('artifacts/tt1772_momentum_transfer')
REFRESH = Path('artifacts/tt1773_momentum_refresh')


def checked(root):
    plan = root/'protocol.json'
    assert all(sha256(Path(k).read_bytes()).hexdigest()==h
               for k,h in json.loads(plan.read_text())['pins'].items())
    result = json.loads((root/'summary.json').read_text())
    assert result['protocol']==sha256(plan.read_bytes()).hexdigest()
    assert result['total']['legal']==np.sum([r['legal'] for r in result['rows']],axis=0).tolist()
    return result


def test_balanced_directions_and_fit():
    with np.load(M.ROOT/'practice.npz') as p:
        x,a,y = p['x'],p['params'],p['legal']
    assert y.shape==(46,66)
    np.testing.assert_allclose(a[2:34]+a[34:],np.tile(2*a[1],(32,1)),atol=1e-12,rtol=0.)
    x = np.c_[np.ones(len(x)),np.clip(x,-3.,3.)]
    d = y[:,2:34].astype(float)-y[:,34:]
    mass = abs(d).sum(1)
    target = d@(a[2:34]-a[1])/(mass+4)[:,None]
    w = np.sqrt(mass/(mass+4))[:,None]
    A = np.vstack([w*x,np.diag(np.sqrt([.5]+[3.]*11))])
    B = np.vstack([w*target,np.zeros((12,6))])
    expected = np.linalg.lstsq(A,B,rcond=None)[0]
    expected[0] += a[1]
    np.testing.assert_allclose(M.Policy.load().weights,expected,atol=1e-12,rtol=0.)


def test_public_prefix_and_clock():
    w = dict(x=[.32,-.63,.90,0.,-4.5,.2],q=[0.,-1.7,-1.42,0.,0.,-.1],
             ref=[0.,-1.7,-1.42,0.,0.,-.1])
    ticks = [w]*7
    model = M.Policy.load()
    assert not model.edit(ticks[:6]).any()
    assert not model.edit([dict(w,x=None)]+ticks[1:]).any()
    assert not model.edit([dict(w,x=[0.,-.63,.90,0.,-4.5,.2])]+ticks[1:]).any()
    assert not model.edit(ticks[:-1]+[dict(w,x=None)]).any()
    out = model.edit(ticks)
    assert out.shape==(32,5) and np.isfinite(out).all() and out.any()
    np.testing.assert_array_equal(out,model.edit(ticks+[None]))
    _,clock,side = M.cue(ticks)
    np.testing.assert_array_equal(M.basis(clock,side)[0,2:6,2],[.16,.16,.16,.08])


def test_separate_transfer_and_feedback():
    locked = checked(TRANSFER)
    refreshed = checked(REFRESH)
    assert locked['total']['legal']==[14,17,17,17,17,14,15]
    assert not locked['passed']
    assert [r['prefix'] for r in locked['rows']]==[r['prefix'] for r in refreshed['rows']]
    with np.load(M.ROOT/'practice.npz') as p:
        assert set(p['prefix']).isdisjoint(r['prefix'] for r in locked['rows'])
    with np.load('artifacts/tt1741_servo_practice/practice.npz') as p:
        np.testing.assert_array_equal(np.array([r['legal'] for r in refreshed['rows']])[:,:2],
                                      p['legal'][46:][:,[0,4]])

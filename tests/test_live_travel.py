import json

import numpy as np
import pytest

from scripts.continual import live_travel as model
from scripts.continual.opening_replay import trajectory


def prior():
    return json.loads((model.ROOT/'fit.json').read_text())['weights']


def test_hold_is_impulse_sum_for_known_prefix():
    rng = np.random.default_rng(1263)
    tape = [(i*33,u,np.zeros(3)) for i,u in enumerate(rng.normal(size=(21,3)))]
    rows = model.Stream(prior()).follow('a',tape)
    w = model.arm.Profile().model.w
    for i,r in enumerate(rows):
        q = trajectory([t[1] for t in tape[:i+1]]+[tape[i][1]]*2,w)
        np.testing.assert_allclose(r['pred']['table'],q[-1]-(q[i-1] if i else 0.))


def test_learns_at_delivery_and_keeps_only_complete_experience():
    m = model.Stream(prior())
    zero = np.zeros(3)
    m.start()
    for i in range(3):
        row,done = m.step(i*33,np.ones(3),zero)
        assert not row['seen'] and done is None
    row,done = m.step(100,zero,[2,1,1])
    assert row['seen']==1 and done['horizon']==100 and done['i']==0
    np.testing.assert_array_equal(done['actual'],[2,1,1])
    m.start()
    current,done = m.step(0,np.ones(3),zero)
    assert done is None and m.reset.n==0 and current['seen']==1
    p = current['pred']
    np.testing.assert_allclose(p['frozen'],p['reset'])
    assert not np.allclose(p['online'],p['reset'])


def test_change_future_writes_and_reads():
    rng = np.random.default_rng(3)
    tape = [(i,np.ones(3),np.zeros(3)) for i in range(10)]
    modified = tape[:6]+[(i,rng.normal(size=3),rng.normal(size=3)) for i in range(6,10)]
    a,b = [model.Stream(prior()).follow('a',t)[5] for t in (tape,modified)]
    for k in a['pred']:
        np.testing.assert_array_equal(a['pred'][k],b['pred'][k])
    assert not np.allclose(a['actual'],b['actual'])


def test_review_rejects_duplicate_and_does_not_pad_unfinished():
    short = [(0,(1,2,3),(0,0,0)),(34,(1,1,1),(0,0,1))]
    out = model.review([('X',short)],prior())
    assert out['overall']['all']=={'n':0}
    assert out['activations'][0]['incomplete']==2
    with pytest.raises(ValueError,match='Repeated'):
        model.review([('X',short),('Y',short)],prior())

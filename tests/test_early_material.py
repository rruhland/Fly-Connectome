import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import early_material as cue, early_material_bound as bound


def test_segment_energy_and_one_mark():
    def point(t, speed):
        return dict(t=t+8., z=.02+speed*t-.5*cue.G*t*t)
    p,q = point(-.12,-2.), point(-.04,-2.)
    assert cue.segment(p,q)==pytest.approx(4.)
    assert cue.single(p,q,point(.045,1.24))==pytest.approx(.62)
    with pytest.raises(ValueError):
        cue.segment(q,q)


def test_prefix_read_has_no_future():
    for name,mode in cue.PANELS.values():
        for row in cue.read(cue.ROOT.parent/name/f'{mode}-0.json.gz'):
            trace = row['trace']
            times, values = cue.observe(trace)
            if not times:
                continue
            for k, val in [('start','prior'),('positive','single'),('energy','energy'),('revision','revised')]:
                i = times[k]
                assert cue.observe([t for t in trace if t['i']<=i])[1][val]==values[val]
                assert val not in cue.observe([t for t in trace if t['i']<i])[1]


def test_shared_clipped_and_incompatible_rates():
    state = np.array([[0,0,0,0]])
    out = bound.advance(state,np.zeros(3),np.ones(3)*20.,1.,0.,np.array([6.]),8)
    np.testing.assert_array_equal(out,[[0,0,7,7]])
    out = bound.advance(state,np.zeros(3),np.zeros(3),1.,0.,np.array([2.]),8)
    assert not len(out)


@pytest.mark.parametrize('file',['results','bound'])
def test_provenance(file):
    data = json.loads((cue.ROOT/(file+'.json')).read_bytes())
    for k,v in data['pins'].items():
        assert sha256(Path(k).read_bytes()).hexdigest()==v


def test_compatibility_never_grows():
    data = json.loads((cue.ROOT/'bound.json').read_bytes())
    assert len(data['rows'])==45
    for row in data['rows']:
        old = set(range(21))
        for stage in cue.STAGES:
            current = set(row['options'][stage])
            assert row['a'] in current and current<=old
            assert row['limits'][stage]>=row['late']
            old = current
        if row['weakMiss']:
            assert row['limits']['energy']==row['late']

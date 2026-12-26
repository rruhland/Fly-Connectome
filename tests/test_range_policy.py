from copy import deepcopy
import json

import numpy as np

from scripts.continual import motor_order as order
from scripts.continual.motor_order import library, prior, sim


def result(module):
    return json.loads((module.ROOT/'results.json').read_text())


def test_first_available_ratio_owns_activation():
    def cue(ratio):
        return dict(readout=dict(h=3),effect=dict(n=1,ratio=ratio,cue=None,request=dict(incoming=-1.3)))
    assert prior.gate([cue(None),cue(.6),cue(.8)])==dict(start=1,h=3,speed=1.3)
    assert prior.gate([cue(.8),cue(.6)]) is None


def test_folds_and_mapped_commands_do_not_borrow_future_pitch():
    data = order.load()
    assert len(data)==14 and all(d['level']==.675 for d in data)
    first, last = result(prior),result(order)
    for study,module in [(first,prior),(last,order)]:
        assert study['stats']==module.summary(study['folds'])
        for g,f in enumerate(study['folds']):
            assert set(f['train'])=={r['seed'] for r in data if r['group']!=g}
            assert {r['seed'] for r in f['rows']}=={r['seed'] for r in data if r['group']==g}
    for r in data:
        f = last['folds'][r['group']]
        raw = np.array(f['models'][1]['w'])
        w = order.mapped(raw,r['swap'])
        np.testing.assert_array_equal(order.mapped(w,r['swap']),raw)
        j = r['trigger']['start']
        altered = deepcopy(r)
        for a in altered['commands'][0][j:]:
            a[1:4] = [99]*3
        u = library.commands(r,w[None])[0]
        np.testing.assert_array_equal(u[:j],r['commands'][0][:j])
        np.testing.assert_array_equal(u,library.commands(altered,w[None])[0])
        np.testing.assert_array_equal(library.features(r),library.features(altered))
        assert abs(np.diff(u[:,1:4],axis=0)).max()<=8
        assert abs(np.diff(u[j-2:,1:4],axis=0,n=2)).max()<=8


def test_library_replay_matches_both_physical_responses():
    d = result(library)
    assert library.summary(d['rows'])==d['stats']
    with sim.runtime() as test:
        rows = [library.assess(r,d['bank'],test) for r in prior.load()]
    assert library.summary(rows)==d['stats']
    for row in rows:
        assert set(row['donors'])=={r['seed'] for r in rows if r['g']!=row['g']}

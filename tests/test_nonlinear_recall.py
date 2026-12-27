"""CL1717. Public stream alignment, prequential weights, retained nonlinear histories."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json

import numpy as np
import pytest

from scripts.continual import nonlinear_recall as model, nonlinear_recall_trials as trial
from scripts.continual import nonlinear_recall_score as score, hold_forecast as recordings


@pytest.fixture(scope='module')
def archive():
    return trial.read(trial.OUT)


def prior():
    return json.loads(model.gate.source.PRIOR.read_bytes())['broad']


def test_pins(archive):
    assert trial.digest(model.ROOT/'PROTOCOL.md')==model.LOCK
    assert trial.digest(trial.REFERENCE)==trial.HASH
    assert sha256(recordings.recorded().encode()).hexdigest()==archive['git'][recordings.SOURCE]
    for d in (archive,json.loads(score.OUT.read_bytes())):
        assert all(trial.digest(k)==v for k,v in d['pins'].items())


def test_first_visit_and_future_suffix():
    state = model.Bank(prior())
    rng = np.random.default_rng(1717)
    du = rng.normal(0.,.2,size=(14,3))
    q = rng.normal(0.,.3,size=(15,3))
    a = model.run(state,du,q)
    b = model.run(model.servo.Body(prior()),du,q)
    np.testing.assert_allclose(a['err'],b['err'],atol=1e-12,rtol=0)
    c = model.run(deepcopy(state),du,q)
    q[6:] += .2
    d = model.run(deepcopy(state),du,q)
    assert c['err'][:5]==d['err'][:5]
    assert c['err'][5]!=d['err'][5]
    assert len(state.states[0][1].rows)==len(du)


def test_mask_no_write():
    state = model.Bank(prior())
    du = np.tile([.1,.0,-.1],(8,1))
    q = np.zeros((9,3))
    model.run(state,du,q)
    state.states[1] = deepcopy(state.states[0])
    state.fresh = 2
    state.mask = True
    out = model.run(state,du,q)
    assert out['keys']==[1,2] and list(state.states)==[0,1]
    for _,s in state.states.values():
        assert len(s.rows)==len(du)


def test_actual_values_and_reference(archive):
    records = trial.read(trial.REFERENCE)['records']
    actual = dict(recordings.read(StringIO(recordings.recorded())))
    own = model.servo.Body(prior())
    for r,v in zip(archive['rows'],records,strict=True):
        assert all(r[k]==v[k] for k in ('kind','key','group','index'))
        ref = r['scores']['route']
        assert ref['keys']==v['keys'] and ref['selected']==v['selected']
        np.testing.assert_allclose(ref['weights'],v['final'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(ref['linear'],v['errors']['full'],atol=1e-8,rtol=0)
        for item in r['scores'].values():
            assert len(item['ms'])==len(item['err'])==len(ref['linear'])
            assert item['total']+1e-8>=sum(item['ms'])
        if r['kind']=='desk':
            u = np.array([x[1] for x in actual[r['key']]])
            q = np.array([x[2] for x in actual[r['key']]])
            d = trial.old.nonlinear(own,u,q)
            np.testing.assert_allclose(d,r['scores']['own']['err'],atol=1e-8,rtol=0)
            np.testing.assert_allclose(d,v['errors']['nonlinear'],atol=1e-8,rtol=0)


def test_report(archive):
    rows = archive['rows']
    result = json.loads(score.OUT.read_bytes())
    assert len(rows)==270
    assert all(result[k]==v for k,v in score.analyze(rows).items())
    assert [r['key'] for r in rows if 'masked' in r['scores']]==['41','46','51','55']
    assert result['stats']['later_except_56']['n']==7


def test_clock_and_conclusion(archive):
    from scripts.continual import nonlinear_recall_clock as elapsed
    data = json.loads(elapsed.OUT.read_bytes())
    assert all(trial.digest(k)==v for k,v in data['pins'].items())
    for r,v in zip(archive['rows'],data['rows'],strict=True):
        assert r['key']==v['key'] and r['kind']==v['kind']
        for name in ('route','pooled'):
            assert len(v[name]['ms'])==len(r['scores'][name]['err'])
            assert all(t>0 for t in v[name]['ms'])
    result = json.loads(score.OUT.read_bytes())
    assert result['stats']['returns']['roles']['masked']['gains']==2
    assert result['stats']['desk']['roles']['linear']['gains']==18
    assert not result['transfer'] and not result['retrieval']

"""CL1718. Model equivalence, bounded histories, stable ordering and timing evidence."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import compact_observer_trials as trial
from scripts.continual.compact_observer_trials import fast,model,read,digest
from scripts.continual import compact_observer_score as score,compact_observer_tail as tail


@pytest.fixture(scope='module')
def kernel():
    with fast.kernel() as select:
        yield select


@pytest.fixture(scope='module')
def prior():
    return json.loads(model.gate.source.PRIOR.read_bytes())['broad']


@pytest.mark.parametrize('recent',[0,1,4,5,41,510,512])
def test_selection(kernel,recent):
    # Force exact ties among every segment including the shared suffix.
    ends = np.cumsum([0,1,2,3,4,5,31,512,0],dtype=np.int32)
    n = len(ends)-1
    rng = np.random.default_rng(1718)
    costs = rng.integers(0,4,(ends[-1]+recent,7)).astype(float)
    ids = np.empty((n,5,7),np.int32)
    kernel(n,recent,512,ends,costs,ids)
    expected = np.full_like(ids,-1)
    for j in range(n):
        history = np.r_[np.arange(ends[j],ends[j+1]),np.arange(ends[-1],len(costs))][-512:]
        for k in range(7):
            order = np.argsort(costs[history,k],kind='stable')[:(5 if k else 3)]
            expected[j,:len(order),k] = history[order]
    np.testing.assert_array_equal(ids,expected)


def feed(a,b,inputs):
    a.reset()
    b.reset()
    for u,q in inputs:
        left = a.tick(u,q)
        right = b.tick(u,q)
        for k in left:
            np.testing.assert_allclose(left[k],right[k],atol=1e-11,rtol=0)
        np.testing.assert_allclose(np.stack([m.previous for m in a.models]),b.previous,atol=1e-11,rtol=0)
    assert a.finish()==b.finish()
    trial.memory(a,b)


def test_overflow_and_reuse(prior,kernel):
    a,b = model.Bank(prior),fast.Compact(prior,kernel)
    rng = np.random.default_rng(1718)
    for n in (2,4,517,15):
        du = rng.integers(-1,2,(n,3))*.125
        q = rng.integers(-1,2,(n,3))*.25
        feed(a,b,zip(np.cumsum(du,axis=0),np.cumsum(q,axis=0)))
        assert all(len(s[-1])<=512 for s in b.states.values())


def test_dormant_and_eviction(prior,kernel):
    a,b = model.Bank(prior),fast.Compact(prior,kernel)
    feed(a,b,np.zeros((4,2,3)))
    for actor in (a,b):
        for i in range(1,8):
            actor.states[i] = deepcopy(actor.states[0])
        actor.fresh = 8
        actor.reset()
    dormant = deepcopy(b.states[6])
    for u,q in np.ones((4,2,3)):
        a.tick(u,q)
        b.tick(u,q)
    assert trial.memory(a,b)==0.
    # Force the same new winner to exercise eviction separately from routing.
    for actor in (a,b):
        actor.route.logs[-1] = actor.route.logs.max()+1
    assert a.finish()==b.finish()
    assert list(b.states)==list(range(1,9)) and trial.memory(a,b)==0.
    for actual,expected in zip(b.states[6],dormant,strict=True):
        np.testing.assert_array_equal(actual,expected)


def test_invalid_inputs(prior,kernel):
    actor = fast.Compact(prior,kernel)
    actor.reset()
    with pytest.raises(ValueError):
        actor.tick([0.,0.,np.nan],np.zeros(3))
    with pytest.raises(ValueError):
        actor.tick(np.zeros(3),np.zeros(2))


def test_trace_and_pins():
    data = read(trial.OUT)
    assert digest(fast.ROOT/'PROTOCOL.md')==fast.LOCK
    for item in data['passes']:
        assert item['threads']==1 and not any(item['max_errors'])
        assert len(item['moves'])==270
        assert sum(n for n,_,_ in item['moves'])==6126
        assert len(item['events'])>0
    result = json.loads(score.OUT.read_bytes())
    assert all(digest(k)==v for k,v in result.pop('pins').items())
    assert score.analyze(data,read(trial.trial.OUT)['rows'])==result
    assert result['passed']
    for i,r in enumerate(result['runs']):
        assert r['compact']['all']['n']==6126
        assert r['compact']['terminal']['n']==270
        assert r['compact']['desk']['n']==395
        if i!=2:
            for j,(_,_,starts) in enumerate(data['passes'][i]['moves']):
                assert (starts['compact']<starts['reference'])==bool((j+i)%2)


def test_tail_diagnostics():
    diagnostics = read(tail.OUT)
    assert all(digest(k)==v for k,v in diagnostics['pins'].items())
    assert diagnostics['report']==tail.analyze(diagnostics['trace'],diagnostics['times'])
    assert diagnostics['comparisons']==tail.repeat(read(trial.OUT),json.loads(tail.CLOCK.read_bytes()))
    assert len(diagnostics['comparisons']['prior_over'])==17

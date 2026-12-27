"""CL1711. Read order, independent regression, retrieval and switch outcomes."""
import json
import numpy as np
import pytest

from scripts.continual import predictive_switch as model,predictive_switch_trials as trial
from scripts.continual import predictive_switch_score as score,predictive_switch_onset as onset


@pytest.fixture(scope='module')
def result():
    return trial.data.read(trial.TRIAL)


@pytest.fixture(scope='module')
def extra():
    return trial.data.read(onset.OUT)


def test_pins(result,extra):
    assert trial.data.digest(model.ROOT/'PROTOCOL.md')==model.LOCK
    assert trial.data.digest(onset.PLAN)==onset.LOCK
    for d in (result,json.loads(score.OUT.read_bytes()),extra):
        assert all(trial.data.digest(k)==v for k,v in d['pins'].items())


def test_causal_read_and_no_future():
    s = model.source.initial()
    a = model.Scratch([s],[1.])
    with pytest.raises(RuntimeError):
        a.observe(np.ones(3))
    du = np.array([.1,.2,.3])
    z = a.predict(du)
    np.testing.assert_allclose(z,s[:24:8]*du)
    with pytest.raises(RuntimeError):
        a.predict(du)
    a.observe(np.zeros(3))
    _,d,q = next(model.source.practice(model.source.SOURCE[0]))
    b = model.Router(s)
    b.movement(d,q)
    altered = q.copy()
    altered[6:]+=100
    x = b.movement(d,q,masked=True)
    y = b.movement(d,altered,masked=True)
    assert x['error'][:5]==y['error'][:5] and x['prob'][:5]==y['prob'][:5]
    assert x['error'][5]!=y['error'][5]


def test_scratch_matches_batch():
    prior = model.source.initial()
    _,u,q = next(model.source.practice(model.source.SOURCE[0]))
    state = model.source.update(prior,u,q)
    candidates = model.Scratch([prior,state],[.1,.9])
    candidates.run(u,q)
    for j,s in enumerate([prior,state]):
        np.testing.assert_allclose(candidates.state(j),model.source.update(s,u,q),atol=1e-9,rtol=0)


def test_mask_and_only_winner_writes():
    prior = model.source.initial()
    router = model.Router(prior)
    router.stored = {0:prior.copy(),1:prior.copy()}
    router.next_key = 2
    _,du,q = next(model.source.practice(model.source.SOURCE[0]))
    r = router.movement(du,q,masked=True)
    assert r['keys']==[1,2] and list(router.stored)==[0,1]
    np.testing.assert_array_equal(router.stored[1],prior)
    r = router.movement(du,q)
    assert r['selected']==1
    np.testing.assert_array_equal(router.stored[0],prior)
    np.testing.assert_allclose(router.stored[1],model.source.update(prior,du,q),atol=1e-9,rtol=0)


def test_main_replay(result):
    rows = trial.experiment()
    assert rows==result['rows']
    expected = json.loads(score.OUT.read_bytes())
    d = score.analyze(rows)
    assert all(expected[k]==v for k,v in d.items())
    assert d['criteria']==dict(protect=True,retrieve=True,transfer=False)
    assert d['stats']['switches']['n']==7 and d['stats']['returns']['n']==6
    assert d['stats']['table_returns']['stats']['masked']['gain']==3
    for r in rows:
        selected = r['logs']['router']['selected']
        assert selected==(1 if r['task']=='table' else 2*(r['group']%2))


def test_onset_uses_only_prior_associations():
    actor = onset.Onset(model.source.initial(),'size')
    assert actor.prefer(2.) is None
    actor.stored = {0:None,1:None,2:None}
    actor.pairs = [(3.,0),(1.,1),(6.,2)]
    assert actor.prefer(2.)==1 and actor.prefer(5.)==2
    del actor.stored[2]
    assert actor.prefer(5.)==0


def test_onset_replay(extra):
    seq = list(trial.stream())
    mixed = onset.interleave(seq)
    for task in ('bounce','table'):
        indices = [j for j in mixed if seq[j][0]['task']==task]
        assert indices==sorted(indices)
    assert onset.run(seq,list(range(len(seq))))==extra['normal']
    assert onset.run(seq,mixed)==extra['mixed']
    assert not extra['normal']['passes'] and extra['mixed']['passes']


def test_onset_key_precision(extra):
    rows = extra['normal']['rows']
    b = [r['size']['key'] for r in rows if r['task']=='bounce']
    t = [r['size']['key'] for r in rows if r['task']=='table']
    assert b==[7.]*24 and len(t)==228 and 7. not in t
    assert 7. in [round(x) for x in t]


def test_retrieval_figure():
    from xml.etree import ElementTree
    from scripts.continual import predictive_switch_plot as plot
    svg = plot.figure(json.loads(score.OUT.read_bytes()))
    ElementTree.fromstring(svg)
    assert svg==plot.SVG.read_text()
